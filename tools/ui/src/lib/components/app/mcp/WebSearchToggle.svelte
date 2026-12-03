<script lang="ts">
	import { Globe } from '@lucide/svelte';
	import { toast } from 'svelte-sonner';
	import * as DropdownMenu from '$lib/components/ui/dropdown-menu';
	import { Switch } from '$lib/components/ui/switch';
	import { HealthCheckStatus } from '$lib/enums';
	import { EXA_SEARCH_ENDPOINT, EXA_SEARCH_TOOL } from '$lib/constants';
	import { isExaSearchEndpoint } from '$lib/utils/mcp';
	import { conversationsStore } from '$lib/stores/conversations.svelte';
	import { mcpStore } from '$lib/stores/mcp.svelte';
	import { toolsStore } from '$lib/stores/tools.svelte';

	let { menu = false }: { menu?: boolean } = $props();
	let updating = $state(false);
	let appServer = $derived(mcpStore.appWebSearchServer);
	let server = $derived(
		appServer ?? mcpStore.getServers().find(({ url }) => isExaSearchEndpoint(url))
	);
	let checked = $derived(
		!!appServer ||
			(!!server &&
				conversationsStore.isMcpServerEnabledForChat(server.id) &&
				toolsStore.isToolEnabled(EXA_SEARCH_TOOL))
	);
	let health = $derived(server && mcpStore.getHealthCheckState(server.id).status);

	async function setEnabled(enabled: boolean) {
		if (appServer || updating || enabled === checked) return;
		updating = true;
		try {
			const savedServer = server;
			const serverId =
				savedServer?.id ??
				mcpStore.addServer({
					name: 'Web Search',
					url: EXA_SEARCH_ENDPOINT,
					enabled: true
				});
			if (enabled && !toolsStore.isToolEnabled(EXA_SEARCH_TOOL)) {
				toolsStore.toggleTool(EXA_SEARCH_TOOL);
			}
			await conversationsStore.setMcpServerOverride(serverId, enabled);

			if (enabled && savedServer) {
				if (!savedServer.enabled) {
					mcpStore.updateServer(serverId, { enabled: true });
				} else if (health === HealthCheckStatus.ERROR) {
					void mcpStore.runHealthCheck(savedServer);
				}
			}
		} catch (error) {
			console.error('Failed to update Web Search:', error);
			toast.error('Could not update Web Search');
		} finally {
			updating = false;
		}
	}
</script>

{#snippet label()}
	<Globe class="size-4 shrink-0" />
	<span class="flex flex-col">
		<span>Web Search</span>
		<span class="text-xs text-muted-foreground">
			{#if checked && health === HealthCheckStatus.ERROR}
				Could not connect to Exa
			{:else if appServer}
				Exa · Enabled in the MoEShift app
			{:else}
				Search the web with Exa
			{/if}
		</span>
	</span>
{/snippet}

{#if menu}
	<DropdownMenu.CheckboxItem
		{checked}
		disabled={updating || !!appServer}
		onCheckedChange={setEnabled}
		closeOnSelect={false}
		class="m-1"
	>
		{@render label()}
	</DropdownMenu.CheckboxItem>
{:else}
	<label class="mb-4 flex items-center gap-3 rounded-lg border px-3 py-2 text-sm">
		{@render label()}
		<Switch
			{checked}
			disabled={updating || !!appServer}
			onCheckedChange={setEnabled}
			class="ml-auto"
		/>
	</label>
{/if}
