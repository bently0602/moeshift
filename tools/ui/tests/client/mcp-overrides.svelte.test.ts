import { afterEach, expect, it } from 'vitest';
import { DatabaseService } from '$lib/services/database.service';
import { conversationsStore } from '$lib/stores/conversations.svelte';

const conversationIds: string[] = [];

async function makeConversation(name: string) {
	const conversation = await DatabaseService.createConversation(name);
	conversationIds.push(conversation.id);
	return conversation;
}

afterEach(async () => {
	conversationsStore.clearActiveConversation();
	conversationsStore.conversations = [];
	for (const id of conversationIds.splice(0)) await DatabaseService.deleteConversation(id);
});

it('applies overlapping toggles to the latest MCP settings', async () => {
	const chat = await makeConversation('Overlapping toggles');
	conversationsStore.activeConversation = chat;
	conversationsStore.conversations = [chat];

	await Promise.all([
		conversationsStore.toggleMcpServerForChat('a'),
		conversationsStore.toggleMcpServerForChat('b'),
		conversationsStore.toggleMcpServerForChat('a')
	]);

	const expected = [
		{ serverId: 'a', enabled: false },
		{ serverId: 'b', enabled: true }
	];
	expect((await DatabaseService.getConversation(chat.id))?.mcpServerOverrides).toEqual(expected);
	expect(conversationsStore.getAllMcpServerOverrides()).toEqual(expected);
	expect(conversationsStore.conversations[0].mcpServerOverrides).toEqual(expected);
});

it('updates the original conversation when an MCP save finishes after switching chats', async () => {
	const first = await makeConversation('First chat');
	const second = await makeConversation('Second chat');
	conversationsStore.conversations = [first, second];
	conversationsStore.activeConversation = second;
	await conversationsStore.setMcpServerOverride('b', true);
	const secondOverrides = [{ serverId: 'b', enabled: true }];

	conversationsStore.activeConversation = first;
	const saving = conversationsStore.toggleMcpServerForChat('a');
	conversationsStore.activeConversation = conversationsStore.conversations[1];
	await saving;

	const firstOverrides = [{ serverId: 'a', enabled: true }];
	expect(conversationsStore.activeConversation?.id).toBe(second.id);
	expect(conversationsStore.getAllMcpServerOverrides()).toEqual(secondOverrides);
	expect(conversationsStore.conversations[0].mcpServerOverrides).toEqual(firstOverrides);
	expect((await DatabaseService.getConversation(first.id))?.mcpServerOverrides).toEqual(
		firstOverrides
	);
	expect((await DatabaseService.getConversation(second.id))?.mcpServerOverrides).toEqual(
		secondOverrides
	);
});
