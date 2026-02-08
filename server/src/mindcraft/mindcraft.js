import { createMindServer, registerAgent, numStateListeners } from './mindserver.js';
import { AgentProcess } from '../process/agent_process.js';
import { getServer } from './mcserver.js';
import open from 'open';
import { readFileSync } from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import settings from '../../settings.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const settings_spec = JSON.parse(readFileSync(path.join(__dirname, 'public/settings_spec.json'), 'utf8'));

let mindserver;
let connected = false;
let agent_processes = {};
let agent_count = 0;
let mindserver_port = 8080;

export async function init(host_public=false, port=8080, auto_open_ui=true) {
    if (connected) {
        console.error('Already initiliazed!');
        return;
    }
    mindserver = createMindServer(host_public, port);
    mindserver_port = port;
    connected = true;
    if (auto_open_ui) {
        setTimeout(() => {
            // check if browser listener is already open
            if (numStateListeners() === 0) {
                open('http://localhost:'+port);
            }
        }, 3000);
    }

    // Auto-create mod bot (brainless JS agent for server commands)
    setTimeout(async () => {
        try {
            const modProfile = {
                name: "mod",
                modes: {
                    self_preservation: false, unstuck: false, cowardice: false,
                    self_defense: false, hunting: false, item_collecting: false,
                    torch_placing: false, elbow_room: false, idle_staring: false,
                    cheat: false,
                },
            };
            await createAgent({
                profile: modProfile,
                load_memory: false,
                init_message: '',
            });
            console.log('Mod bot created automatically');
        } catch (error) {
            console.warn('Failed to auto-create mod bot:', error.message);
        }
    }, 1000);
}

export async function createAgent(agentSettings) {
    if (!agentSettings.profile.name) {
        console.error('Agent name is required in profile');
        return {
            success: false,
            error: 'Agent name is required in profile'
        };
    }
    agentSettings = JSON.parse(JSON.stringify(agentSettings));

    // Fill missing fields: prefer runtime settings, fall back to settings_spec defaults
    for (let key in settings_spec) {
        if (!(key in agentSettings) && !settings_spec[key].required) {
            agentSettings[key] = (key in settings) ? settings[key] : settings_spec[key].default;
        }
    }

    let agent_name = agentSettings.profile.name;
    const agentIndex = agent_count++;
    const viewer_port = 3000 + agentIndex;
    registerAgent(agentSettings, viewer_port);
    let load_memory = agentSettings.load_memory || false;
    let init_message = agentSettings.init_message || null;

    try {
        try {
            const server = await getServer(agentSettings.host, agentSettings.port, agentSettings.minecraft_version);
            agentSettings.host = server.host;
            agentSettings.port = server.port;
            agentSettings.minecraft_version = server.version;
        } catch (error) {
            console.warn(`Error getting server:`, error);
            if (agentSettings.minecraft_version === "auto") {
                agentSettings.minecraft_version = null;
            }
            console.warn(`Attempting to connect anyway...`);
        }

        const agentProcess = new AgentProcess(agent_name, mindserver_port);
        agentProcess.start(load_memory, init_message, agentIndex);
        agent_processes[agentSettings.profile.name] = agentProcess;
    } catch (error) {
        console.error(`Error creating agent ${agent_name}:`, error);
        destroyAgent(agent_name);
        return {
            success: false,
            error: error.message
        };
    }
    return {
        success: true,
        error: null
    };
}

export function getAgentProcess(agentName) {
    return agent_processes[agentName];
}

export function startAgent(agentName) {
    if (agent_processes[agentName]) {
        agent_processes[agentName].forceRestart();
    }
    else {
        console.error(`Cannot start agent ${agentName}; not found`);
    }
}

export function stopAgent(agentName) {
    if (agent_processes[agentName]) {
        agent_processes[agentName].stop();
    }
}

export function destroyAgent(agentName) {
    if (agent_processes[agentName]) {
        agent_processes[agentName].stop();
        delete agent_processes[agentName];
    }
}

export function shutdown() {
    console.log('Shutting down');
    for (let agentName in agent_processes) {
        agent_processes[agentName].stop();
    }
    setTimeout(() => {
        process.exit(0);
    }, 2000);
}
