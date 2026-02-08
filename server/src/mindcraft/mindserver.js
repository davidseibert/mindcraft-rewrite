import { Server } from 'socket.io';
import express from 'express';
import http from 'http';
import path from 'path';
import fs from 'fs';
import { execSync } from 'child_process';
import { fileURLToPath } from 'url';
import * as mindcraft from './mindcraft.js';
import { Rcon } from 'rcon-client';
import settings from '../../settings.js';
const __dirname = path.dirname(fileURLToPath(import.meta.url));

// --- System stats collection ---
const HOST_PROC = process.env.HOST_PROC || '/proc';
let prevCpuTicks = null; // { total: [...], cores: [[...], ...] }

function parseCpuTicks() {
    try {
        const stat = fs.readFileSync(`${HOST_PROC}/stat`, 'utf8');
        const lines = stat.split('\n');
        const result = { total: null, cores: [] };
        for (const line of lines) {
            if (line.startsWith('cpu')) {
                const parts = line.trim().split(/\s+/);
                const name = parts[0];
                const ticks = parts.slice(1).map(Number);
                if (name === 'cpu') {
                    result.total = ticks;
                } else {
                    result.cores.push(ticks);
                }
            }
        }
        return result;
    } catch {
        return null;
    }
}

function calcUsage(prev, cur) {
    if (!prev || !cur || prev.length === 0 || cur.length === 0) return 0;
    const prevIdle = prev[3] + (prev[4] || 0); // idle + iowait
    const curIdle = cur[3] + (cur[4] || 0);
    const prevTotal = prev.reduce((a, b) => a + b, 0);
    const curTotal = cur.reduce((a, b) => a + b, 0);
    const totalDelta = curTotal - prevTotal;
    const idleDelta = curIdle - prevIdle;
    if (totalDelta <= 0) return 0;
    return Math.round(((totalDelta - idleDelta) / totalDelta) * 100);
}

function getMemoryStats() {
    try {
        const meminfo = fs.readFileSync(`${HOST_PROC}/meminfo`, 'utf8');
        const vals = {};
        for (const line of meminfo.split('\n')) {
            const m = line.match(/^(\w+):\s+(\d+)/);
            if (m) vals[m[1]] = parseInt(m[2], 10); // in kB
        }
        const totalKB = vals.MemTotal || 0;
        const availKB = vals.MemAvailable || 0;
        const usedKB = totalKB - availKB;
        return {
            total_gb: +(totalKB / 1048576).toFixed(1),
            used_gb: +(usedKB / 1048576).toFixed(1),
            percent: totalKB > 0 ? Math.round((usedKB / totalKB) * 100) : 0,
        };
    } catch {
        return null;
    }
}

function getGpuStats() {
    try {
        const out = execSync(
            'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,name --format=csv,noheader,nounits',
            { timeout: 3000, encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'] }
        ).trim();
        if (!out) return null;
        const gpus = out.split('\n').map(line => {
            const [util, memUsed, memTotal, temp, ...nameParts] = line.split(',').map(s => s.trim());
            return {
                name: nameParts.join(',') || 'GPU',
                utilization: parseInt(util, 10),
                memory_used_mb: parseInt(memUsed, 10),
                memory_total_mb: parseInt(memTotal, 10),
                temperature: parseInt(temp, 10),
            };
        });
        return gpus;
    } catch {
        return null;
    }
}

function getSystemStats() {
    const curTicks = parseCpuTicks();
    let cpu = null;
    if (curTicks && prevCpuTicks) {
        cpu = {
            aggregate: calcUsage(prevCpuTicks.total, curTicks.total),
            cores: curTicks.cores.map((core, i) =>
                calcUsage(prevCpuTicks.cores[i], core)
            ),
        };
    }
    prevCpuTicks = curTicks;
    return {
        cpu,
        memory: getMemoryStats(),
        gpu: getGpuStats(),
    };
}

// Mindserver is:
// - central hub for communication between all agent processes
// - api to control from other languages and remote users 
// - host for webapp

let io;
let server;
const agent_connections = {};
const agent_listeners = [];
const brain_connections = {}; // { agentName: { socket, mode } }

const SETTINGS_DEFAULTS = {
    minecraft_version: 'auto',
    host: '127.0.0.1',
    port: 55916,
    auth: 'offline',
    load_memory: false,
    init_message: 'Respond with hello world and your name',
    only_chat_with: [],
    speak: false,
    allow_vision: false,
    blocked_actions: ['!checkBlueprint', '!checkBlueprintLevel', '!getBlueprint', '!getBlueprintLevel'],
    narrate_behavior: true,
    chat_ingame: true,
    render_bot_view: false,
    allow_insecure_coding: false,
    code_timeout_mins: -1,
    task: null,
    spawn_timeout: 30,
};

// --- RCON client (lazy-connect) ---
let rcon = null;

async function sendRconCommand(command) {
    if (!rcon || !rcon.authenticated) {
        rcon = await Rcon.connect({
            host: settings.rcon_host,
            port: settings.rcon_port,
            password: settings.rcon_password,
        });
    }
    // RCON commands don't use a leading slash (that's a chat convention)
    if (command.startsWith('/')) command = command.slice(1);
    return await rcon.send(command);
}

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
            if (!settings.profile?.name) {
                console.error('Agent name is required in profile');
                callback({ success: false, error: 'Agent name is required in profile' });
                return;
            }
            // Fill missing fields with defaults
            for (let key in SETTINGS_DEFAULTS) {
                if (!(key in settings)) {
                    settings[key] = SETTINGS_DEFAULTS[key];
                }
            }
            // Strip unknown keys
            const allowedKeys = new Set([...Object.keys(SETTINGS_DEFAULTS), 'profile']);
            for (let key in settings) {
                if (!allowedKeys.has(key)) {
                    delete settings[key];
                }
            }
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

                    // Python owns the lifecycle — auto-destroy the agent
                    console.log(`Auto-destroying agent ${agentName} (Python brain disconnected)`);
                    if (agent_connections[agentName]) {
                        mindcraft.destroyAgent(agentName);
                        delete agent_connections[agentName];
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
            if (agent_connections[agentName]?.socket) {
                agent_connections[agentName].socket.emit('restart-agent');
            }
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

        // Brain → RCON: execute a raw server command (e.g. /give, /clear)
        socket.on('brain-server-command', async (data) => {
            const { id, command } = data;
            console.log(`[rcon] brain-server-command id=${id} cmd="${command}"`);
            try {
                const result = await sendRconCommand(command);
                console.log(`[rcon] result: ${result}`);
            } catch (err) {
                console.error(`[rcon] error: ${err.message}`);
            }
            socket.emit('brain-server-command-result', { id });
        });

        // Brain → RCON: execute batch of server commands
        socket.on('brain-server-commands', async (data) => {
            const { id, commands } = data;
            console.log(`[rcon] brain-server-commands id=${id} count=${commands?.length}`);
            for (const command of commands) {
                try {
                    const result = await sendRconCommand(command);
                    console.log(`[rcon] ${command} → ${result}`);
                } catch (err) {
                    console.error(`[rcon] ${command} error: ${err.message}`);
                }
                await new Promise(r => setTimeout(r, 50));
            }
            socket.emit('brain-server-commands-result', { id });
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
            const systemStats = getSystemStats();
            for (let listener of agent_listeners) {
                listener.emit('state-update', states);
                listener.emit('system-stats', systemStats);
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