/// <reference types="node" />`
import * as Mindcraft from "./src/mindcraft/mindcraft.js";
import settings from "./settings.js";

// these environment variables override certain settings
if (process.env.MINECRAFT_HOST) {
  settings.host = process.env.MINECRAFT_HOST;
}
if (process.env.MINECRAFT_PORT) {
  settings.port = process.env.MINECRAFT_PORT;
}
if (process.env.MINDSERVER_PORT) {
  settings.mindserver_port = process.env.MINDSERVER_PORT;
}
if (process.env.INSECURE_CODING) {
  settings.allow_insecure_coding = true;
}
if (process.env.BLOCKED_ACTIONS) {
  settings.blocked_actions = JSON.parse(process.env.BLOCKED_ACTIONS);
}
if (process.env.RCON_HOST) {
  settings.rcon_host = process.env.RCON_HOST;
}
if (process.env.RCON_PORT) {
  settings.rcon_port = parseInt(process.env.RCON_PORT);
}
if (process.env.RCON_PASSWORD) {
  settings.rcon_password = process.env.RCON_PASSWORD;
}
Mindcraft.init(true, settings.mindserver_port, settings.auto_open_ui);

console.log("MindServer running, waiting for brain connections...");
