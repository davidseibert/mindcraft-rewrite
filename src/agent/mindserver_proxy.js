import { io } from 'socket.io-client';
import { randomUUID } from 'crypto';
import convoManager from './conversation.js';
import { setSettings } from './settings.js';
import settings from './settings.js';
import { getFullState } from './library/full_state.js';
import { containsCommand, executeCommand, truncCommandMessage, isAction } from './commands/index.js';

// agent's individual connection to the mindserver
// always connect to localhost

class MindServerProxy {
    constructor() {
        if (MindServerProxy.instance) {
            return MindServerProxy.instance;
        }
        
        this.socket = null;
        this.connected = false;
        this.agents = [];
        this._pendingBrainPrompts = new Map();
        this._pendingBrainHandleMessages = new Map();
        this._brainConnected = false;
        this._brainMode = null;
        MindServerProxy.instance = this;
    }

    async connect(name, port) {
        if (this.connected) return;
        
        this.name = name;
        this.socket = io(`http://localhost:${port}`);

        await new Promise((resolve, reject) => {
            this.socket.on('connect', resolve);
            this.socket.on('connect_error', (err) => {
                console.error('Connection failed:', err);
                reject(err);
            });
        });

        this.connected = true;
        console.log(name, 'connected to MindServer');

        this.socket.on('disconnect', () => {
            console.log('Disconnected from MindServer');
            this.connected = false;
            if (this.agent) {
                this.agent.cleanKill('Disconnected from MindServer. Killing agent process.');
            }
        });

        this.socket.on('chat-message', (agentName, json) => {
            if (this._brainMode === 'agent') {
                // Phase 9: forward bot-to-bot chat to Python brain
                this.socket.emit('brain-bot-chat', {
                    agent_name: this.name,
                    sender: agentName,
                    message: json.message,
                    start: json.start || false,
                    end: json.end || false,
                });
            } else {
                convoManager.receiveFromBot(agentName, json);
            }
        });

        this.socket.on('agents-status', (agents) => {
            this.agents = agents;
            convoManager.updateAgents(agents);
            if (this.agent?.task) {
                console.log(this.agent.name, 'updating available agents');
                this.agent.task.updateAvailableAgents(agents);
            }
        });

        this.socket.on('restart-agent', (agentName) => {
            console.log(`Restarting agent: ${agentName}`);
            this.agent.cleanKill();
        });
		
        this.socket.on('send-message', (data) => {
            try {
                this.agent.respondFunc(data.from, data.message);
            } catch (error) {
                console.error('Error: ', JSON.stringify(error, Object.getOwnPropertyNames(error)));
            }
        });

        this.socket.on('brain-prompt-response', (data) => {
            const pending = this._pendingBrainPrompts.get(data.id);
            if (pending) {
                clearTimeout(pending.timeout);
                this._pendingBrainPrompts.delete(data.id);
                if (data.error) {
                    pending.reject(new Error(data.error));
                } else {
                    pending.resolve(data.response);
                }
            }
        });

        this.socket.on('brain-status', (data) => {
            this._brainConnected = data.connected;
            this._brainMode = data.connected ? (data.mode || 'prompt') : null;
            console.log(`Brain status: ${data.connected ? 'connected' : 'disconnected'} (mode=${this._brainMode})`);
            // If brain just connected in agentic/agent mode and self-prompter is active, forward to Python
            if (data.connected && (this._brainMode === 'agentic' || this._brainMode === 'agent') && this.agent?.self_prompter?.isActive()) {
                console.log('Forwarding active self-prompter to Python brain');
                this.sendBrainSelfPromptStart(this.agent.name, this.agent.self_prompter.prompt);
            }
        });

        this.socket.on('get-full-state', (callback) => {
            try {
                const state = getFullState(this.agent);
                callback(state);
            } catch (error) {
                console.error('Error getting full state:', error);
                callback(null);
            }
        });

        // Brain asks JS to execute a raw server command (e.g. /give, /clear)
        this.socket.on('brain-server-command', async (data) => {
            const { id, agent_name, command } = data;
            this.agent.bot.chat(command);
            this.socket.emit('brain-server-command-result', { id, agent_name });
        });

        // Phase 2: Brain asks JS to build system prompt
        this.socket.on('brain-build-prompt', async (data) => {
            try {
                const history = data.history || [];
                const template = data.template || this.agent.prompter.profile.conversing;
                const examples = template.includes('$EXAMPLES')
                    ? this.agent.prompter.convo_examples
                    : null;
                const systemPrompt = await this.agent.prompter.replaceStrings(
                    template,
                    history,
                    examples
                );
                this.socket.emit('brain-build-prompt-result', {
                    id: data.id,
                    agent_name: data.agent_name,
                    system_prompt: systemPrompt,
                });
            } catch (error) {
                console.error('Error building prompt:', error);
                this.socket.emit('brain-build-prompt-result', {
                    id: data.id,
                    agent_name: data.agent_name,
                    system_prompt: '',
                });
            }
        });

        // Phase 2: Brain asks JS to execute a command
        this.socket.on('brain-execute-command', async (data) => {
            try {
                const { id, agent_name, command, full_response, source } = data;

                // Format and display the chat message based on show_command_syntax setting
                const command_name = containsCommand(full_response);
                if (command_name) {
                    if (settings.show_command_syntax === "full") {
                        this.agent.routeResponse(source, full_response);
                    } else if (settings.show_command_syntax === "shortened") {
                        let pre_message = full_response.substring(0, full_response.indexOf(command_name)).trim();
                        let chat_message = `*used ${command_name.substring(1)}*`;
                        if (pre_message.length > 0)
                            chat_message = `${pre_message}  ${chat_message}`;
                        this.agent.routeResponse(source, chat_message);
                    } else {
                        let pre_message = full_response.substring(0, full_response.indexOf(command_name)).trim();
                        if (pre_message.length > 0)
                            this.agent.routeResponse(source, pre_message);
                    }
                }

                // Execute the command
                let execute_res = await executeCommand(this.agent, full_response);
                console.log('Brain executed:', command_name, 'and got:', execute_res);

                // Handle self-prompter interaction
                const self_prompt = source === 'system' || source === agent_name;
                this.agent.self_prompter.handleUserPromptedCmd(self_prompt, isAction(command_name));

                this.socket.emit('brain-execute-command-result', {
                    id,
                    agent_name,
                    result: execute_res || null,
                });
            } catch (error) {
                console.error('Error executing brain command:', error);
                this.socket.emit('brain-execute-command-result', {
                    id: data.id,
                    agent_name: data.agent_name,
                    result: `Error: ${error.message}`,
                });
            }
        });

        // Phase 7a: Brain asks JS to execute generated code in SES sandbox
        this.socket.on('brain-execute-code', async (data) => {
            try {
                const { id, agent_name, code } = data;
                const coder = this.agent.coder;

                // Pause unstuck mode during code execution (matches coder.generateCode behavior)
                this.agent.bot.modes.pause('unstuck');

                const { lockdown } = await import('./library/lockdown.js');
                lockdown();

                const staged = await coder._stageCode(code);
                if (!staged || !staged.func) {
                    this.socket.emit('brain-execute-code-result', {
                        id, agent_name,
                        output: '', runtime_error: 'Failed to stage code.', success: false,
                    });
                    return;
                }

                const lintResult = await coder._lintCode(staged.src_lint_copy);
                if (lintResult) {
                    this.socket.emit('brain-execute-code-result', {
                        id, agent_name,
                        output: '', lint_error: lintResult, success: false,
                    });
                    return;
                }

                try {
                    await staged.func.main(this.agent.bot);
                    const output = this.agent.actions.getBotOutputSummary();
                    this.socket.emit('brain-execute-code-result', {
                        id, agent_name,
                        output: output || '', success: true,
                    });
                } catch (e) {
                    const output = this.agent.actions.getBotOutputSummary();
                    this.socket.emit('brain-execute-code-result', {
                        id, agent_name,
                        output: output || '',
                        runtime_error: e.toString(),
                        success: false,
                    });
                }
            } catch (error) {
                console.error('Error in brain-execute-code:', error);
                this.socket.emit('brain-execute-code-result', {
                    id: data.id, agent_name: data.agent_name,
                    output: '', runtime_error: `Internal error: ${error.message}`, success: false,
                });
            }
        });

        // Phase 7c: Brain asks JS to capture a vision screenshot
        this.socket.on('brain-vision-capture', async (data) => {
            try {
                const { id, agent_name, look_type, params } = data;
                const vi = this.agent.vision_interpreter;

                if (!vi || !vi.allow_vision || !vi.camera) {
                    this.socket.emit('brain-vision-capture-result', {
                        id, agent_name,
                        image_base64: '', center_block: '',
                        success: false,
                        error: 'Vision is disabled or camera not available.',
                    });
                    return;
                }

                const bot = this.agent.bot;
                const { Vec3 } = await import('vec3');
                const fs = await import('fs');

                if (look_type === 'player') {
                    const playerName = params.player_name;
                    const direction = params.direction || 'at';
                    const player = bot.players[playerName]?.entity;
                    if (!player) {
                        this.socket.emit('brain-vision-capture-result', {
                            id, agent_name,
                            image_base64: '', center_block: '',
                            success: false,
                            error: `Could not find player ${playerName}`,
                        });
                        return;
                    }
                    if (direction === 'with') {
                        await bot.look(player.yaw, player.pitch);
                    } else {
                        await bot.lookAt(new Vec3(player.position.x, player.position.y + player.height, player.position.z));
                    }
                } else if (look_type === 'position') {
                    const { x, y, z } = params;
                    await bot.lookAt(new Vec3(x, y + 2, z));
                } else {
                    this.socket.emit('brain-vision-capture-result', {
                        id, agent_name,
                        image_base64: '', center_block: '',
                        success: false,
                        error: `Unknown look_type: ${look_type}`,
                    });
                    return;
                }

                const filename = await vi.camera.capture();
                const imageBuffer = fs.readFileSync(`${vi.fp}/${filename}.jpg`);
                const image_base64 = imageBuffer.toString('base64');
                const center_block = vi.getCenterBlockInfo();

                this.socket.emit('brain-vision-capture-result', {
                    id, agent_name, image_base64, center_block,
                    success: true,
                });
            } catch (error) {
                console.error('Error in brain-vision-capture:', error);
                this.socket.emit('brain-vision-capture-result', {
                    id: data.id, agent_name: data.agent_name,
                    image_base64: '', center_block: '',
                    success: false,
                    error: `Internal error: ${error.message}`,
                });
            }
        });

        // Phase 2: Brain sends chat output
        this.socket.on('brain-chat-output', (data) => {
            if (this._brainMode === 'agent') {
                // Phase 9: Python owns conversation routing — just open chat
                this.agent.openChat(data.message);
            } else {
                this.agent.routeResponse(data.source, data.message);
            }
        });

        // Phase 2: Brain syncs history entries
        this.socket.on('brain-history-sync', (data) => {
            if (data.entries) {
                for (const entry of data.entries) {
                    this.agent.history.add(entry.name, entry.content);
                }
            }
        });

        // Phase 2: Brain signals handleMessage is done
        this.socket.on('brain-handle-message-done', (data) => {
            const pending = this._pendingBrainHandleMessages.get(data.id);
            if (pending) {
                clearTimeout(pending.timeout);
                this._pendingBrainHandleMessages.delete(data.id);
                pending.resolve({ used_command: data.used_command });
            }
        });

        // Request settings and wait for response
        await new Promise((resolve, reject) => {
            const timeout = setTimeout(() => {
                reject(new Error('Settings request timed out after 5 seconds'));
            }, 5000);

            this.socket.emit('get-settings', name, (response) => {
                clearTimeout(timeout);
                if (response.error) {
                    return reject(new Error(response.error));
                }
                setSettings(response.settings);
                this.socket.emit('connect-agent-process', name);
                resolve();
            });
        });
    }

    setAgent(agent) {
        this.agent = agent;
    }

    getAgents() {
        return this.agents;
    }

    getNumOtherAgents() {
        return this.agents.length - 1;
    }

    login() {
        this.socket.emit('login-agent', this.agent.name);
    }

    shutdown() {
        this.socket.emit('shutdown');
    }

    hasBrainConnected() {
        return this._brainConnected;
    }

    getBrainMode() {
        return this._brainMode;
    }

    sendBrainHandleMessage(agentName, requestId, source, message, maxResponses, history, behaviorLog, handleSettings, commandList, blockedCommands = [], timeoutMs = 120000) {
        return new Promise((resolve, reject) => {
            const timer = setTimeout(() => {
                this._pendingBrainHandleMessages.delete(requestId);
                reject(new Error('Brain handle-message request timed out'));
            }, timeoutMs);

            this._pendingBrainHandleMessages.set(requestId, { resolve, reject, timeout: timer });

            this.socket.emit('brain-handle-message', {
                id: requestId,
                agent_name: agentName,
                source,
                message,
                max_responses: maxResponses,
                history,
                behavior_log: behaviorLog,
                settings: handleSettings,
                command_list: commandList,
                blocked_commands: blockedCommands,
            });
        });
    }

    sendBrainSelfPromptStart(agentName, prompt) {
        this.socket.emit('brain-self-prompt-start', { agent_name: agentName, prompt });
    }

    sendBrainSelfPromptPause(agentName) {
        this.socket.emit('brain-self-prompt-pause', { agent_name: agentName });
    }

    sendBrainSelfPromptStop(agentName) {
        this.socket.emit('brain-self-prompt-stop', { agent_name: agentName });
    }

    sendBrainPromptRequest(agentName, requestId, history, systemPrompt, timeoutMs = 60000) {
        return new Promise((resolve, reject) => {
            const timer = setTimeout(() => {
                this._pendingBrainPrompts.delete(requestId);
                reject(new Error('Brain prompt request timed out'));
            }, timeoutMs);

            this._pendingBrainPrompts.set(requestId, { resolve, reject, timeout: timer });

            this.socket.emit('brain-prompt-request', {
                agent_name: agentName,
                id: requestId,
                history: history,
                system_prompt: systemPrompt,
            });
        });
    }

    getSocket() {
        return this.socket;
    }
}

// Create and export a singleton instance
export const serverProxy = new MindServerProxy();

// for chatting with other bots
export function sendBotChatToServer(agentName, json) {
    serverProxy.getSocket().emit('chat-message', agentName, json);
}

// for sending general output to server for display
export function sendOutputToServer(agentName, message) {
    serverProxy.getSocket().emit('bot-output', agentName, message);
}
