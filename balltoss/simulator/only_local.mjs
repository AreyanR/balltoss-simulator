// Loaded before a Node.js controller script, so it can only connect to this computer.
// A script with comma's address written into it gets an error instead of reaching comma's real rig.

import net from "node:net";
import tls from "node:tls";

const isLocal = (host) => host === "127.0.0.1" || host === "localhost";

function refuse(address) {
	throw new Error(`The simulator only lets controller scripts connect to this computer, not ${address}`);
}

const realFetch = globalThis.fetch;
globalThis.fetch = (address, options) => {
	const url = new URL(String(address?.url ?? address));
	if (!isLocal(url.hostname)) refuse(url.host);
	return realFetch(address, options);
};

const RealWebSocket = globalThis.WebSocket;
globalThis.WebSocket = class extends RealWebSocket {
	constructor(address, protocols) {
		const url = new URL(address);
		if (!isLocal(url.hostname)) refuse(url.host);
		super(address, protocols);
	}
};

// everything else that connects goes through these two
tls.connect = () => refuse("a secure (https) address");
const realConnect = net.Socket.prototype.connect;
net.Socket.prototype.connect = function (...options) {
	const first = Array.isArray(options[0]) ? options[0][0] : options[0];
	const host = first?.host ?? first?.hostname;
	if (host && !isLocal(host)) refuse(host);
	return realConnect.apply(this, options);
};
