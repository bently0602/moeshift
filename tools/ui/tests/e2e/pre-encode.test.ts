import { expect, test } from '@playwright/test';
import type { ApiChatCompletionRequest } from '$lib/types/api';

test('KV warm-up keeps the tools and transcript used by the next chat turn', async ({ page }) => {
	const tools = ['get_datetime', 'read_file', 'grep_search'].map((name) => ({
		type: 'function',
		function: { name, description: name, parameters: { type: 'object', properties: {} } }
	}));
	const toolCall = {
		index: 0,
		id: 'call_date',
		type: 'function',
		function: { name: 'get_datetime', arguments: '{}' }
	};
	const toolResult = 'The current date is 2026-11-29.';
	const assistant = {
		role: 'assistant',
		content: 'It is November 29.',
		reasoning_content: 'Read the date.'
	};
	const chatRequests: ApiChatCompletionRequest[] = [];

	await page.addInitScript(() => {
		localStorage.setItem(
			'LlamaUi.config',
			JSON.stringify({
				preEncodeConversation: true,
				titleGenerationUseLLM: false,
				sendOnEnter: true
			})
		);
		localStorage.setItem('LlamaUi.disabledTools', JSON.stringify(['read_file']));
		localStorage.setItem('LlamaUi.alwaysAllowedTools', JSON.stringify(['builtin:get_datetime']));
	});
	await page.route('**/props?*', (route) =>
		route.fulfill({ json: { default_generation_settings: { n_ctx: 4096 } } })
	);
	await page.route('**/v1/models', (route) =>
		route.fulfill({ json: { data: [{ id: 'test-model' }] } })
	);
	await page.route('**/tools', (route) =>
		route.fulfill({
			json:
				route.request().method() === 'GET'
					? tools.map((definition) => ({ definition }))
					: { plain_text_response: toolResult }
		})
	);
	await page.route('**/slots', (route) => route.fulfill({ json: [{ is_processing: false }] }));
	await page.route('**/v1/chat/completions', (route) => {
		const request = route.request().postDataJSON();
		if (request.n_predict === 0) return route.fulfill({ json: { choices: [] } });
		chatRequests.push(request);
		const delta = chatRequests.length === 1 ? { tool_calls: [toolCall] } : assistant;
		return route.fulfill({
			contentType: 'text/event-stream',
			body: `data: ${JSON.stringify({ choices: [{ delta }] })}\n\ndata: [DONE]\n\n`
		});
	});

	await page.goto('/');
	const input = page.getByPlaceholder('Type a message...');
	const warmupRequest = page.waitForRequest(
		(request) =>
			request.url().endsWith('/v1/chat/completions') && request.postDataJSON().n_predict === 0
	);
	await input.fill('What is the date?');
	await input.press('Enter');
	const warmup = (await warmupRequest).postDataJSON();
	const enabledTools = [tools[0], tools[2]];
	expect(warmup.tools).toEqual(enabledTools);
	expect(warmup.stream).toBe(false);
	expect(warmup.add_generation_prompt).toBe(false);
	expect(warmup.messages).toEqual([...chatRequests[1].messages, assistant]);
	expect(warmup.messages).toContainEqual({
		role: 'tool',
		content: toolResult,
		tool_call_id: toolCall.id
	});

	await input.fill('And the month?');
	await input.press('Enter');
	await expect.poll(() => chatRequests.length).toBe(3);
	expect(chatRequests[2].tools).toEqual(warmup.tools);
	expect(chatRequests[2].messages.slice(0, -1)).toMatchObject(warmup.messages);
});
