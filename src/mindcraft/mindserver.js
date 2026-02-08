import { Server } from 'socket.io';
import express from 'express';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import * as mindcraft from './mindcraft.js';
import { readFileSync } from 'fs';
const __dirname = path.dirname(fileURLToPath(import.meta.url));

// Mindserver is:
// - central hub for communication between all agent processes
// - api to control from other languages and remote users 
// - host for webapp

let io;
let server;
const agent_connections = {};
const agent_listeners = [];
const brain_connections = {}; // { agentName: { socket, mode } }
const pending_command_senders = {}; // { requestId: senderSocket } — routes results back to caller

const settings_spec = JSON.parse(readFileSync(path.join(__dirname, 'public/settings_spec.json'), 'utf8'));

class AgentConnection {
    constructor(settings, viewer_port) {
        this.socket = null;
        this.settings = settings;
        this.in_game = false;
        this.full_state = null;
        this.viewer_port = viewer_port;
    }
    setSettings(settings) {
        this.settings = settings;
    }
}

export function registerAgent(settings, viewer_port) {
    let agentConnection = new AgentConnection(settings, viewer_port);
    agent_connections[settings.profile.name] = agentConnection;
}

export function logoutAgent(agentName) {
    if (agent_connections[agentName]) {
        agent_connections[agentName].in_game = false;
        agentsStatusUpdate();
    }
}

// Initialize the server
export function createMindServer(host_public = false, port = 8080) {
    const app = express();
    server = http.createServer(app);
    io = new Server(server);

    // Serve static files
    const __dirname = path.dirname(fileURLToPath(import.meta.url));
    app.use(express.static(path.join(__dirname, 'public')));

    // Socket.io connection handling
    io.on('connection', (socket) => {
        let curAgentName = null;
        console.log('Client connected');

        agentsStatusUpdate(socket);

        socket.on('create-agent', async (settings, callback) => {
            console.log('API create agent...');
            for (let key in settings_spec) {
                if (!(key in settings)) {
                    if (settings_spec[key].required) {
                        callback({ success: false, error: `Setting ${key} is required` });
                        return;
                    }
                    else {
                        settings[key] = settings_spec[key].default;
                    }
                }
            }
            for (let key in settings) {
                if (!(key in settings_spec)) {
                    delete settings[key];
                }
            }
            if (settings.profile?.name) {
                if (settings.profile.name in agent_connections) {
                    callback({ success: false, error: 'Agent already exists' });
                    return;
                }
                let returned = await mindcraft.createAgent(settings);
                callback({ success: returned.success, error: returned.error });
                let name = settings.profile.name;
                if (!returned.success && agent_connections[name]) {
                    mindcraft.destroyAgent(name);
                    delete agent_connections[name];
                }
                agentsStatusUpdate();
            }
            else {
                console.error('Agent name is required in profile');
                callback({ success: false, error: 'Agent name is required in profile' });
            }
        });

        socket.on('get-settings', (agentName, callback) => {
            if (agent_connections[agentName]) {
                callback({ settings: agent_connections[agentName].settings });
            } else {
                callback({ error: `Agent '${agentName}' not found.` });
            }
        });

        socket.on('connect-agent-process', (agentName) => {
            if (agent_connections[agentName]) {
                agent_connections[agentName].socket = socket;
                agentsStatusUpdate();
            }
        });

        socket.on('login-agent', (agentName) => {
            if (agent_connections[agentName]) {
                agent_connections[agentName].socket = socket;
                agent_connections[agentName].in_game = true;
                curAgentName = agentName;
                agentsStatusUpdate();

                // Set mod to creative mode after spawn
                if (agentName === 'mod') {
                    setTimeout(() => {
                        socket.emit('brain-server-command', {
                            id: 'mod-gamemode',
                            agent_name: 'mod',
                            command: '/gamemode creative mod',
                        });
                    }, 2000);
                }
            }
            else {
                console.warn(`Unregistered agent ${agentName} tried to login`);
            }
        });

        socket.on('disconnect', () => {
            if (agent_connections[curAgentName]) {
                console.log(`Agent ${curAgentName} disconnected`);
                agent_connections[curAgentName].in_game = false;
                agent_connections[curAgentName].socket = null;
                agentsStatusUpdate();
            }
            if (agent_listeners.includes(socket)) {
                removeListener(socket);
            }
            // Clean up brain connections for this socket
            for (const agentName in brain_connections) {
                if (brain_connections[agentName].socket === socket) {
                    const disconnectedMode = brain_connections[agentName].mode;
                    console.log(`Brain disconnected for agent: ${agentName} (mode=${disconnectedMode})`);
                    delete brain_connections[agentName];

                    // Python owns the lifecycle — auto-destroy the agent (except mod)
                    if (agentName === 'mod') {
                        console.log('Mod brain disconnected, keeping agent alive');
                    } else {
                        console.log(`Auto-destroying agent ${agentName} (Python brain disconnected)`);
                        if (agent_connections[agentName]) {
                            mindcraft.destroyAgent(agentName);
                            delete agent_connections[agentName];
                        }
                    }
                    agentsStatusUpdate();
                }
            }
        });

        socket.on('chat-message', (agentName, json) => {
            if (!agent_connections[agentName]) {
                console.warn(`Agent ${agentName} tried to send a message but is not logged in`);
                return;
            }
            console.log(`${curAgentName} sending message to ${agentName}: ${json.message}`);
            agent_connections[agentName].socket.emit('chat-message', curAgentName, json);
        });

        socket.on('set-agent-settings', (agentName, settings) => {
            const agent = agent_connections[agentName];
            if (agent) {
                agent.setSettings(settings);
                agent.socket.emit('restart-agent');
            }
        });

        socket.on('restart-agent', (agentName) => {
            console.log(`Restarting agent: ${agentName}`);
            agent_connections[agentName].socket.emit('restart-agent');
        });

        socket.on('stop-agent', (agentName) => {
            mindcraft.stopAgent(agentName);
        });

        socket.on('start-agent', (agentName) => {
            mindcraft.startAgent(agentName);
        });

        socket.on('destroy-agent', (agentName) => {
            if (agent_connections[agentName]) {
                mindcraft.destroyAgent(agentName);
                delete agent_connections[agentName];
            }
            agentsStatusUpdate();
        });

        socket.on('stop-all-agents', () => {
            console.log('Killing all agents');
            for (let agentName in agent_connections) {
                mindcraft.stopAgent(agentName);
            }
        });

        socket.on('shutdown', () => {
            console.log('Shutting down');
            for (let agentName in agent_connections) {
                mindcraft.stopAgent(agentName);
            }
            // wait 2 seconds
            setTimeout(() => {
                console.log('Exiting MindServer');
                process.exit(0);
            }, 2000);
            
        });

		socket.on('send-message', (agentName, data) => {
			if (!agent_connections[agentName]) {
				console.warn(`Agent ${agentName} not in game, cannot send message via MindServer.`);
				return
			}
			try {
				agent_connections[agentName].socket.emit('send-message', data)
			} catch (error) {
				console.error('Error: ', error);
			}
		});

        socket.on('bot-output', (agentName, message) => {
            io.emit('bot-output', agentName, message);
        });

        // --- Brain bridge events (Python brain ↔ JS body) ---

        socket.on('brain-connect', (data) => {
            const agentName = data.agent_name;
            const mode = data.mode || 'prompt';
            brain_connections[agentName] = { socket, mode };
            console.log(`Brain connected for agent: ${agentName} (mode=${mode})`);
            // Notify the agent process that a brain is now connected
            if (agent_connections[agentName]?.socket) {
                agent_connections[agentName].socket.emit('brain-status', { connected: true, mode });
            }
        });

        socket.on('brain-execute-command', (data) => {
            const { agent_name } = data;
            if (!agent_connections[agent_name]?.socket) {
                console.warn(`brain-execute-command: agent ${agent_name} not found or no socket`);
                return;
            }
            // Phase 2 (agentic): forward to agent process for execution + result
            if (data.id) {
                agent_connections[agent_name].socket.emit('brain-execute-command', data);
            } else {
                // Phase 0 compat: simple command execution
                agent_connections[agent_name].socket.emit('send-message', { from: 'BRAIN', message: data.command });
            }
        });

        // Agent → Brain: delegate full handleMessage
        socket.on('brain-handle-message', (data) => {
            const brain = brain_connections[data.agent_name];
            if (brain) {
                brain.socket.emit('brain-handle-message', data);
            } else {
                console.warn(`brain-handle-message: no brain for ${data.agent_name}`);
            }
        });

        // Brain → Agent: return command execution result
        socket.on('brain-execute-command-result', (data) => {
            const brain = brain_connections[data.agent_name];
            if (brain) {
                brain.socket.emit('brain-execute-command-result', data);
            }
        });

        // Brain → Agent: chat output
        socket.on('brain-chat-output', (data) => {
            const agent = agent_connections[data.agent_name];
            if (agent?.socket) {
                agent.socket.emit('brain-chat-output', data);
            }
        });

        // Brain → Agent: history sync
        socket.on('brain-history-sync', (data) => {
            const agent = agent_connections[data.agent_name];
            if (agent?.socket) {
                agent.socket.emit('brain-history-sync', data);
            }
        });

        // Brain → Agent: handle-message done
        socket.on('brain-handle-message-done', (data) => {
            const agent = agent_connections[data.agent_name];
            if (agent?.socket) {
                agent.socket.emit('brain-handle-message-done', data);
            }
        });

        // Agent → Brain: self-prompter control
        socket.on('brain-self-prompt-start', (data) => {
            const brain = brain_connections[data.agent_name];
            if (brain) {
                brain.socket.emit('brain-self-prompt-start', data);
            }
        });

        socket.on('brain-self-prompt-pause', (data) => {
            const brain = brain_connections[data.agent_name];
            if (brain) {
                brain.socket.emit('brain-self-prompt-pause', data);
            }
        });

        socket.on('brain-self-prompt-stop', (data) => {
            const brain = brain_connections[data.agent_name];
            if (brain) {
                brain.socket.emit('brain-self-prompt-stop', data);
            }
        });

        // Brain → Agent: execute generated code in SES sandbox
        socket.on('brain-execute-code', (data) => {
            const agent = agent_connections[data.agent_name];
            if (agent?.socket) {
                agent.socket.emit('brain-execute-code', data);
            }
        });

        // Agent → Brain: code execution result
        socket.on('brain-execute-code-result', (data) => {
            const brain = brain_connections[data.agent_name];
            if (brain) {
                brain.socket.emit('brain-execute-code-result', data);
            }
        });

        // Brain → Agent: capture vision (lookAt + screenshot)
        socket.on('brain-vision-capture', (data) => {
            const agent = agent_connections[data.agent_name];
            if (agent?.socket) {
                agent.socket.emit('brain-vision-capture', data);
            }
        });

        // Agent → Brain: vision capture result
        socket.on('brain-vision-capture-result', (data) => {
            const brain = brain_connections[data.agent_name];
            if (brain) {
                brain.socket.emit('brain-vision-capture-result', data);
            }
        });

        // Brain → Agent: execute a raw server command (e.g. /give, /clear)
        // pending_command_senders is defined at module scope so all sockets share it.

        socket.on('brain-server-command', (data) => {
            const { agent_name, id } = data;
            console.log(`[cmd] brain-server-command id=${id} agent=${agent_name} cmd="${data.command}"`);
            if (!agent_connections[agent_name]?.socket) {
                console.log(`[cmd] SKIP: no socket for agent ${agent_name}`);
                return;
            }
            if (id) pending_command_senders[id] = socket;
            agent_connections[agent_name].socket.emit('brain-server-command', data);
        });

        // Agent → Brain: server command result
        socket.on('brain-server-command-result', (data) => {
            const sender = pending_command_senders[data.id];
            console.log(`[cmd] brain-server-command-result id=${data.id} agent=${data.agent_name} sender=${sender ? 'tracked' : 'NOT tracked'}`);
            if (sender) {
                sender.emit('brain-server-command-result', data);
                delete pending_command_senders[data.id];
            } else {
                const brain = brain_connections[data.agent_name];
                console.log(`[cmd] fallback to brain: ${brain ? 'found' : 'NOT found'}`);
                if (brain) brain.socket.emit('brain-server-command-result', data);
            }
        });

        // Brain → Agent: execute batch of server commands
        socket.on('brain-server-commands', (data) => {
            const { agent_name, id, commands } = data;
            console.log(`[cmd] brain-server-commands id=${id} agent=${agent_name} count=${commands?.length}`);
            if (!agent_connections[agent_name]?.socket) {
                console.log(`[cmd] SKIP: no socket for agent ${agent_name}`);
                return;
            }
            if (id) pending_command_senders[id] = socket;
            agent_connections[agent_name].socket.emit('brain-server-commands', data);
        });

        // Agent → Brain: batch server commands result
        socket.on('brain-server-commands-result', (data) => {
            const sender = pending_command_senders[data.id];
            console.log(`[cmd] brain-server-commands-result id=${data.id} agent=${data.agent_name} sender=${sender ? 'tracked' : 'NOT tracked'}`);
            if (sender) {
                sender.emit('brain-server-commands-result', data);
                delete pending_command_senders[data.id];
            } else {
                const brain = brain_connections[data.agent_name];
                console.log(`[cmd] fallback to brain: ${brain ? 'found' : 'NOT found'}`);
                if (brain) brain.socket.emit('brain-server-commands-result', data);
            }
        });

        // Phase 9: Agent → Brain: forward incoming bot-to-bot chat
        socket.on('brain-bot-chat', (data) => {
            const brain = brain_connections[data.agent_name];
            if (brain) {
                brain.socket.emit('brain-bot-chat', data);
            }
        });

        // Phase 9: Brain → target Agent: send bot-to-bot message
        socket.on('brain-send-bot-chat', (data) => {
            const target = agent_connections[data.target];
            if (target?.socket) {
                target.socket.emit('chat-message', data.agent_name, {
                    message: data.message,
                    start: data.start || false,
                    end: data.end || false,
                });
            }
        });

        // --- End brain bridge events ---

        socket.on('listen-to-agents', () => {
            addListener(socket);
        });
    });

    let host = host_public ? '0.0.0.0' : 'localhost';
    server.listen(port, host, () => {
        console.log(`MindServer running on port ${port}`);
    });

    return server;
}

function agentsStatusUpdate(socket) {
    if (!socket) {
        socket = io;
    }
    let agents = [];
    for (let agentName in agent_connections) {
        const conn = agent_connections[agentName];
        agents.push({
            name: agentName, 
            in_game: conn.in_game,
            viewerPort: conn.viewer_port,
            socket_connected: !!conn.socket
        });
    };
    socket.emit('agents-status', agents);
}


let listenerInterval = null;
function addListener(listener_socket) {
    agent_listeners.push(listener_socket);
    if (agent_listeners.length === 1) {
        listenerInterval = setInterval(async () => {
            const states = {};
            for (let agentName in agent_connections) {
                let agent = agent_connections[agentName];
                if (agent.in_game) {
                    try {
                        const state = await new Promise((resolve) => {
                            agent.socket.emit('get-full-state', (s) => resolve(s));
                        });
                        states[agentName] = state;
                    } catch (e) {
                        states[agentName] = { error: String(e) };
                    }
                }
            }
            for (let listener of agent_listeners) {
                listener.emit('state-update', states);
            }
        }, 1000);
    }
}

function removeListener(listener_socket) {
    agent_listeners.splice(agent_listeners.indexOf(listener_socket), 1);
    if (agent_listeners.length === 0) {
        clearInterval(listenerInterval);
        listenerInterval = null;
    }
}

// Optional: export these if you need access to them from other files
export const getIO = () => io;
export const getServer = () => server;
export const numStateListeners = () => agent_listeners.length;