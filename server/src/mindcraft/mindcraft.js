import { createMindServer, registerAgent, numStateListeners } from './mindserver.js';
import { AgentProcess } from '../process/agent_process.js';
import { getServer } from './mcserver.js';
import open from 'open';
import settings from '../../settings.js';

const SETTINGS_DEFAULTS = {
    minecraft_version: 'auto',
    host: '127.0.0.1',
    port: 55916,
    auth: 'offline',
    base_profile: 'survival',
    load_memory: false,
    init_message: 'Respond with hello world and your name',
    only_chat_with: [],
    speak: false,
    allow_vision: false,
    blocked_actions: ['!checkBlueprint', '!checkBlueprintLevel', '!getBlueprint', '!getBlueprintLevel'],
    relevant_docs_count: 5,
    max_messages: 15,
    num_examples: 2,
    max_commands: -1,
    narrate_behavior: true,
    log_all_prompts: false,
    show_command_syntax: 'full',
    chat_ingame: true,
    chat_bot_messages: true,
    render_bot_view: false,
    allow_insecure_coding: false,
    code_timeout_mins: -1,
    task: null,
    spawn_timeout: 30,
};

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

    // Fill missing fields: prefer runtime settings, fall back to defaults
    for (let key in SETTINGS_DEFAULTS) {
        if (!(key in agentSettings)) {
            agentSettings[key] = (key in settings) ? settings[key] : SETTINGS_DEFAULTS[key];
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
            const server = await getServer(settings.host, settings.port, settings.minecraft_version);
            agentSettings.host = server.host;
            agentSettings.port = server.port;
            agentSettings.minecraft_version = server.version;
        } catch (error) {
            console.warn(`Error getting server:`, error);
            if (settings.minecraft_version === "auto") {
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
