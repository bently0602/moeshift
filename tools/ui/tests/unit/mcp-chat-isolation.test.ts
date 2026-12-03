import { afterEach, expect, it, vi } from 'vitest';
import { agenticStore } from '$lib/stores/agentic.svelte';
import { ChatService } from '$lib/services/chat.service';
import { MCPService } from '$lib/services/mcp.service';
import { permissionsStore } from '$lib/stores/permissions.svelte';
import { MCPTransportType, MessageRole, ToolPermissionDecision } from '$lib/enums';
import { MCP_CHAT_DISCOVERY_WAIT_MS } from '$lib/constants/mcp';
import type { MCPConnection, OpenAIToolDefinition } from '$lib/types';

vi.mock('$app/environment', () => ({ browser: true, dev: false, building: false }));

vi.mock('$lib/stores/settings.svelte', () => ({
	config: () => ({
		mcpServers: [
			{ id: 'a', name: 'Server A', url: 'https://a.example/mcp', enabled: true },
			{ id: 'b', name: 'Server B', url: 'https://b.example/mcp', enabled: true }
		]
	}),
	settingsStore: {}
}));
vi.mock('$lib/stores/server.svelte', () => ({ serverStore: { props: {} } }));
vi.mock('$lib/stores/models.svelte', () => ({ modelsStore: { models: [] } }));
vi.mock('$lib/services/tools.service', () => ({ ToolsService: { list: async () => [] } }));
vi.mock('$lib/stores/permissions.svelte', () => ({
	permissionsStore: { hasTool: () => false, allowTools: vi.fn() }
}));
vi.hoisted(() => {
	vi.stubGlobal('localStorage', { getItem: () => null });
});

afterEach(() => {
	vi.useRealTimers();
	vi.restoreAllMocks();
});

function connectionFor(serverName: string): MCPConnection {
	return {
		serverName,
		transportType: MCPTransportType.STREAMABLE_HTTP,
		tools: [{ name: `lookup_${serverName}`, inputSchema: { type: 'object' } }]
	} as MCPConnection;
}

it('pins a tool schema, permission and server route to the chat that advertised it', async () => {
	const connect = vi.spyOn(MCPService, 'connect').mockImplementation(
		async (name) =>
			({
				serverName: name,
				transportType: MCPTransportType.STREAMABLE_HTTP,
				tools: [
					{ name: 'lookup', description: `Tool from ${name}`, inputSchema: { type: 'object' } }
				]
			}) as MCPConnection
	);
	const disconnect = vi.spyOn(MCPService, 'disconnect').mockResolvedValue();
	const callTool = vi.spyOn(MCPService, 'callTool').mockImplementation(async (connection) => ({
		content: `Result from ${connection.serverName}`,
		isError: false
	}));
	let releaseFirst!: () => void;
	const firstPaused = new Promise<void>((resolve) => {
		releaseFirst = resolve;
	});
	const send = vi
		.spyOn(ChatService, 'sendMessage')
		.mockImplementation(async (messages, options) => {
			const server = messages[0].content;
			expect(options?.tools?.[0].function.description).toBe(`Tool from ${server}`);
			if (messages.length > 1) {
				expect(messages.at(-1)?.content).toBe(`Result from ${server}`);
				options?.onChunk?.('Finished');
				return;
			}
			if (server === 'a') await firstPaused;
			options?.onToolCallChunk?.(
				JSON.stringify([
					{
						id: 'call_lookup',
						type: 'function',
						function: { name: 'lookup', arguments: '{}' }
					}
				])
			);
		});
	const run = (conversationId: string, serverId: string) =>
		agenticStore.runAgenticFlow({
			conversationId,
			messages: [{ role: MessageRole.USER, content: serverId }],
			perChatOverrides: [{ serverId, enabled: true }],
			callbacks: {}
		});

	const a = run('chat-a', 'a');
	await vi.waitFor(() => expect(send).toHaveBeenCalledTimes(1));
	const b = run('chat-b', 'b');
	await vi.waitFor(() =>
		expect(agenticStore.pendingPermissionRequest('chat-b')?.serverLabel).toBe(
			'https://b.example/mcp'
		)
	);
	releaseFirst();

	await vi.waitFor(() =>
		expect(agenticStore.pendingPermissionRequest('chat-a')?.serverLabel).toBe(
			'https://a.example/mcp'
		)
	);
	expect(disconnect).not.toHaveBeenCalled();
	agenticStore.resolvePermission('chat-a', ToolPermissionDecision.ALWAYS_SERVER);
	expect(await a).toMatchObject({ handled: true, completed: { messages: expect.any(Array) } });
	expect(permissionsStore.allowTools).toHaveBeenCalledWith(['mcp-a:lookup']);
	expect(callTool.mock.calls[0][0].serverName).toBe('a');

	agenticStore.resolvePermission('chat-b', ToolPermissionDecision.ONCE);
	expect(await b).toMatchObject({ handled: true, completed: { messages: expect.any(Array) } });
	expect(callTool.mock.calls[1][0].serverName).toBe('b');
	expect(disconnect).toHaveBeenCalledWith(expect.objectContaining({ serverName: 'a' }));

	const followup = run('chat-b', 'b');
	await vi.waitFor(() =>
		expect(agenticStore.pendingPermissionRequest('chat-b')?.serverLabel).toBe(
			'https://b.example/mcp'
		)
	);
	expect(connect).toHaveBeenCalledTimes(2);
	agenticStore.resolvePermission('chat-b', ToolPermissionDecision.ONCE);
	expect(await followup).toMatchObject({
		handled: true,
		completed: { messages: expect.any(Array) }
	});
});

it('starts with the tools found by the deadline and includes late tools on a later turn', async () => {
	vi.useFakeTimers();
	let finishDiscovery!: (connection: MCPConnection) => void;
	const slowServer = new Promise<MCPConnection>((resolve) => {
		finishDiscovery = resolve;
	});
	const connect = vi
		.spyOn(MCPService, 'connect')
		.mockImplementation(async (name) => (name === 'a' ? slowServer : connectionFor(name)));
	vi.spyOn(MCPService, 'disconnect').mockResolvedValue();
	const send = vi.spyOn(ChatService, 'sendMessage').mockResolvedValue();
	const run = () =>
		agenticStore.runAgenticFlow({
			conversationId: 'chat-with-slow-server',
			messages: [{ role: MessageRole.USER, content: 'Hello' }],
			perChatOverrides: [
				{ serverId: 'a', enabled: true },
				{ serverId: 'b', enabled: true }
			],
			callbacks: {}
		});

	const firstTurn = run();
	await vi.advanceTimersByTimeAsync(MCP_CHAT_DISCOVERY_WAIT_MS - 1);
	expect(send).not.toHaveBeenCalled();
	await vi.advanceTimersByTimeAsync(1);
	expect(send).toHaveBeenCalledOnce();
	await firstTurn;
	const toolNames = (call: number) =>
		send.mock.calls[call][1]?.tools?.map((tool: OpenAIToolDefinition) => tool.function.name);
	expect(toolNames(0)).toEqual(['lookup_b']);

	const nextTurn = run();
	await vi.advanceTimersByTimeAsync(0);
	expect(send).toHaveBeenCalledTimes(2);
	await nextTurn;
	expect(toolNames(1)).toEqual(['lookup_b']);

	finishDiscovery(connectionFor('a'));
	await vi.advanceTimersByTimeAsync(0);
	await run();
	expect(connect).toHaveBeenCalledTimes(2);
	expect(toolNames(2)).toEqual(['lookup_a', 'lookup_b']);
	expect(toolNames(0)).toEqual(['lookup_b']);
});

it('falls back to plain chat at the deadline and stops waiting immediately on cancel', async () => {
	vi.useFakeTimers();
	const discoverySignals: AbortSignal[] = [];
	vi.spyOn(MCPService, 'connect').mockImplementation(
		async (_name, _config, _info, _caps, _phase, _handlers, signal) => {
			discoverySignals.push(signal!);
			return new Promise<MCPConnection>((_, reject) => {
				signal?.addEventListener('abort', () => reject(signal.reason), { once: true });
			});
		}
	);
	vi.spyOn(MCPService, 'disconnect').mockResolvedValue();
	const send = vi.spyOn(ChatService, 'sendMessage').mockResolvedValue();
	const run = (conversationId: string, signal?: AbortSignal) =>
		agenticStore.runAgenticFlow({
			conversationId,
			messages: [{ role: MessageRole.USER, content: 'Hello' }],
			perChatOverrides: [{ serverId: 'a', enabled: true }],
			callbacks: {},
			signal
		});

	const waiting = run('chat-with-no-ready-tools');
	await vi.advanceTimersByTimeAsync(MCP_CHAT_DISCOVERY_WAIT_MS);
	expect(await waiting).toEqual({ handled: false });
	expect(discoverySignals[0].aborted).toBe(false);

	const controller = new AbortController();
	const cancelled = run('cancelled-chat', controller.signal);
	await vi.advanceTimersByTimeAsync(0);
	controller.abort();
	expect(await cancelled).toEqual({ handled: true });
	expect(discoverySignals[1].aborted).toBe(true);
	expect(send).not.toHaveBeenCalled();
});
