import { Blueprint } from './construction_tasks.js';

/**
 * Minimal Task wrapper — stores task data, blueprint, and blocked actions.
 *
 * Task initialization, goal generation, validation, and world setup
 * are now owned by the Python brain (Phase 8 migration).
 */
export class Task {
    constructor(agent, task_data, taskStartTime = null) {
        this.agent = agent;
        this.data = null;
        this.blocked_actions = [];
        this.name = agent.name;

        if (task_data) {
            console.log('Task data received:', task_data.task_id || task_data.type || 'unknown');
            this.data = task_data;

            // Store blueprint for query access (checkBlueprint, etc.)
            if (task_data.type === 'construction' && task_data.blueprint) {
                this.blueprint = new Blueprint(task_data.blueprint);
            }

            // Blocked actions (indexed by agent count_id)
            if (task_data.blocked_actions) {
                this.blocked_actions = task_data.blocked_actions[agent.count_id.toString()] || [];
            }
            if (task_data.goal)
                this.blocked_actions.push('!endGoal');
            if (task_data.conversation)
                this.blocked_actions.push('!endConversation');
        } else {
            console.log('No task.');
        }
    }

    updateAvailableAgents(agents) {
        this.available_agents = agents;
    }
}
