# hermes-quench

Use [Quench](https://github.com/DeeStiz/quench) with Hermes Agent on the same Mac. The provider reads the local server's chat catalog, served context lengths and per-model reasoning settings. No extra Python packages, cloud account or API key required.

## Install

Start Quench on its default local endpoint `http://127.0.0.1:8090/v1`. Run these commands on the Hermes host in the profile your phone uses.

```sh
hermes plugins install DeeStiz/hermes-quench --enable
hermes auth add quench
hermes auth status quench
```

Restart long-running Hermes clients when idle. Open **Providers → Quench** to check configuration, then choose **Quench** in the chat model picker. This does not switch your current model. If your app caches the list, reconnect and refresh the model picker.

Tested against Hermes Agent revision `a6a705983d`. Requires flat user `model-provider` discovery, ProviderProfile account cards and ConfigStore. Only the default keyless loopback server is supported. Leave `QUENCH_API_KEY` unset. The native client uses a nonsecret placeholder. Catalog requests send no credentials, follow no redirects and never load a model.

## Discovery and automatic refresh

The native `quench` profile registers at import and fetches the catalog on demand. It caches results in memory for 30 seconds. A failed read keeps the last successful catalog and retries after five seconds. Hermes can cache picker results separately.

`hermes auth add quench` installs a picker snapshot for clients that read per-model metadata from configuration. `hermes auth refresh quench` updates it. Both require a successful live read. The snapshot uses Hermes' named chat-completions route, which takes precedence over native transport hooks. Existing `custom:quench` aliases keep working. For native transport alone, skip the auth commands and explicitly select provider `quench` and a model ID. Without a snapshot the account card will show setup instructions and some clients may omit the picker entry.

For automatic snapshot updates install the included optional hook once after setup. Skip this if you already run a catalog sync hook.

```sh
cd "${HERMES_HOME:-$HOME/.hermes}/plugins"
ln -s hermes-quench/quench-sync quench-sync
hermes plugins enable quench-sync
```

The hook checks on session open (at most once per 30 seconds per process) and hourly when the gateway is idle. It only updates an existing local route. Restart the gateway when idle after enabling hooks. Manual refresh works without a gateway.

## What changes

Back up your profile's config.yaml before adopting an existing local route. Setup manages these fields in that profile.

- `providers.quench.models` lists chat models with served `context_length` and `reasoning_efforts`. The first returned model becomes the route default on creation. A missing existing default blocks refresh. Entries absent from the server are removed unless they have additional model settings.
- `providers.quench.discover_models` is false so generic discovery cannot reintroduce non-chat lanes.
- `model_overrides.quench` records context and reasoning support. Other fields such as vision overrides survive. Concurrent config edits cause a version conflict instead of a blind overwrite.

The mobile Providers screen uses `/api/providers/oauth`. Hermes exposes the plugin there through an external account card. Connected means the local catalog is configured. It is not a server health check. The chat picker uses `/api/model/options`. Some Hermes versions insert **none** even for models that require reasoning. The native request hook substitutes the server default for unsupported levels. On named routes choose an advertised level. Models with fixed reasoning have no selectable levels.

## Remove or test

Disable `quench-sync` first if enabled, unlink only the symlink you created, then run `hermes plugins uninstall hermes-quench`. Restore your previous configuration or remove the generated route and overrides if no longer needed. Plugin removal leaves user configuration intact.

Run `python3.15 test_provider.py` for offline tests. To check integration, use a disposable Hermes profile with the install commands above and compare the picker against `/v1/models` filtered to the LLM lane with chat capability.

Apache-2.0. Independent community plugin.
