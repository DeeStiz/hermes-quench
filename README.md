# hermes-quench

Use [Quench](https://github.com/DeeStiz/quench) as a native Hermes Agent provider on the same Mac. It discovers chat models, served context lengths and supported reasoning levels at the default keyless loopback endpoint `http://127.0.0.1:8090/v1`.

## Install

Run Quench first. On the Hermes host, use the same profile as your phone.

```sh
hermes plugins install DeeStiz/hermes-quench --enable
hermes auth add quench
hermes auth status quench
```

Open **Providers → Quench** and select a model in the chat picker. After upgrading, run `hermes auth refresh quench` once to seed the picker. Restart clients that were running during installation when idle. Your default model stays unchanged.

Hermes registers the local server URL in this profile's auth store without selecting a new default or storing any key. Connected means configured. The plugin exposes one native account card. Catalog requests use no proxy, follow no redirects and never load a model. Use only the default loopback endpoint.

## Upgrade from 0.2

Run `hermes plugins update hermes-quench` followed by `hermes auth add quench`. Setup removes the old generated `QUENCH_API_KEY=quench-local` assignment only if it is unambiguous. It preserves other values and duplicate declarations for manual review. Refresh the app's Providers screen. No conversation edits are needed.

## Upgrade from 0.1

Back up the profile's config.yaml and .env. If you have a custom Quench route, check it points to the default local URL. Keep any manual overrides you need under `model_overrides.quench`. Remove the old generated context and reasoning overrides so the live catalog can supply them.

1. Disable any old standalone `quench-catalog` writer. Run `hermes plugins update hermes-quench`.
2. Remove the named `providers.quench` endpoint and any equivalent legacy custom entry. For saved model aliases, keep the model ID, use `provider: quench`, and remove the old URL and placeholder key.
3. Run `hermes auth add quench`. Confirm the account and picker before starting a new turn.

The native profile accepts the old `custom:quench` spelling so saved sessions can resume without editing history. A configured endpoint can still shadow native routing. Setup refuses a remaining `providers.quench` entry.

## Tool loops and context compression

For Qwen4 Low with automatic tool selection and the terminal available, the provider asks Hermes to group related read-only checks and keep the evidence needed to verify its answer. Every eight tool rounds it asks whether any material questions remain. This is advice only. It leaves the tools available, runs no commands, and keeps the saved conversation unchanged.

On Low in the Hermes GUI, a silent tool run shows its activity, requested tool count and elapsed time at the first tool batch after 15 seconds. Further updates appear at tool boundaries at least 45 seconds apart. Assistant commentary resets the wait. A single long model request or tool can take longer. Updates use the interim chat display and stay out of the saved conversation and model input. Disabling interim messages also disables these updates.

On Qwen4 each request has a reasoning token target. Low uses 512, High 2048 and XHigh 8192. None disables thinking. To change a target, set `QUENCH_REASONING_BUDGET_LOW`, `QUENCH_REASONING_BUDGET_HIGH` or `QUENCH_REASONING_BUDGET_XHIGH` in the Hermes process environment to an integer from 1 through 131200 or `unlimited`. An explicit request budget takes precedence. Quench can finish a verification block before closing reasoning, so the token count can exceed the target slightly. The normal completion limit still applies to the whole reply.

If two assistant tool rounds since the last user message have the same reasoning (at least 256 characters) or visible progress text (at least 80 characters), the next automatic Qwen4 request asks for a final answer from the available results with thinking and tools off. Only whitespace is normalized. Tool arguments and results can differ. This can cut an investigation short if it repeats a long status update. The same guard catches a replay of three distinct single-tool calls in the same order with identical results. The original transcript stays intact. A new user message starts a fresh check. An explicit required or named tool choice is preserved.

Hermes normally starts a summary in the background while tools run. On the same Quench server that can queue the next chat request behind the summary. For Quench sessions using automatic, main or Quench compression, the plugin skips speculative summaries. Hermes still compresses inline when needed and can pause the conversation then. Quench summaries request thinking off when supported. For Qwen4 they also disable tool selection and end with a reminder to summarize the supplied history as text. An explicitly separate compression provider keeps its own behavior. No new external route is configured.

## Catalog updates

The native profile checks the catalog on demand with a 30-second in-memory cache. A failed read keeps the last good result in that process and retries after five seconds. Hermes separately caches model IDs. When a change to another account invalidates that cache, the first mobile picker request can arrive before discovery finishes. Quench supplies the most recent verified list of local chat IDs through the provider's `fallback_models` field. Hermes still controls which providers the profile can use.

Each profile keeps its own `cache/quench-chat-models.json` with just the local endpoint and model IDs. A successful discovery replaces the list, including removing old IDs. An offline server can leave the last list visible until the next successful check. A read-only home keeps the fallback in memory. Run `hermes auth refresh quench` to refresh immediately. For automatic session-open and hourly idle refresh, enable the optional cache hook once.

```sh
cd "${HERMES_HOME:-$HOME/.hermes}/plugins"
ln -s hermes-quench/quench-sync quench-sync
hermes plugins enable quench-sync
```

## Compatibility

Tested with Hermes Agent revision `a6a705983d`. Hermes exposes the external account card through `/api/providers/oauth`. Its picker and CLI bypass the provider's supported-effort hook. The plugin adapts the in-memory provider registry, explicit configuration check and menu functions in `menus.py` to supply exact Quench levels and disable flags. It resolves the active profile on each call. Hermes internally requires its standard no-key signal for session readiness. The local OpenAI client uses an empty key and rejects Authorization headers. No Hermes source files are modified. These internal APIs may change with Hermes updates. Check `/api/model/options` after upgrading.

Unsupported efforts fall back to the model default. Fixed reasoning models send no effort. The picker reports served context instead of the architecture maximum.

## Remove or test

Disable `quench-sync` if enabled and unlink only the symlink you created. Run `hermes auth logout quench` and `hermes plugins uninstall hermes-quench`. Restart long-running clients.

Run `python3.15 test_provider.py` for offline tests. For integration checks, compare a disposable profile's picker against the LLM chat rows from `/v1/models`.

Apache-2.0. Independent community plugin.
