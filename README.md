# llm-openai-codex

LLM plugin for accessing ChatGPT/Codex-backed OpenAI models through the Responses API.

## Changes from the original plugin

- Package renamed to `llm-openai-codex`.
- Model prefix changed to `codex/`.
- Plugin-owned auth is stored in LLM's user config directory as `auth-codex.json`, with borrowed fallback to `${CODEX_HOME:-~/.codex}/auth.json`.
- `llm codex` auth commands manage login, local or SCP import, status, refresh,
  and logout.
- Explicit `verbosity` option maps to Responses API `text.verbosity`.
- Extra Responses API options are forwarded when LLM accepts them.
- Missing `account_id` values are derived from OAuth JWT claims when possible.
- Added `llm codex usage` showing current Codex plan usage.
- Registers known fallback Codex models such as `gpt-6-astra`, in addition to
  the models discovered from the Codex API.
- Added OpenAI's server-side `web_search` tool via `-T WebSearch` (shared
  with LLM's built-in OpenAI models) or `-o web_search 1`.
- Streams visible reasoning summaries and round-trips encrypted reasoning
  between turns.
- Tool call names stream as soon as the model starts a call, before the
  arguments finish generating.
- Sends a stable prompt cache key, so continued conversations and tool call
  chains reuse cached input tokens.

## Installation

Install the plugin in the same environment as [LLM](https://llm.datasette.io/):

```bash
llm install llm-openai-codex
```

Requires Python 3.11 or later (Python 3.10 users stay on 0.11.0), LLM 0.34 or
later and OpenAI Python SDK newer than 3.0.0, following
LLM's `httpx2` dependency stack. Installation resolves these dependencies
automatically. The plugin uses the SDK's HTTP client; it does not require a
separate `httpx` installation.

## Authentication: plugin-owned or borrowed

The plugin can use ChatGPT OAuth credentials from two places, in this order:

1. **Plugin-owned auth** at `auth-codex.json` in LLM's user config directory. This is used whenever the file exists. Create it with `llm codex login`, copy local Codex CLI credentials with `llm codex import`, or import a remote access-token snapshot over SCP.
2. **Borrowed Codex CLI auth** at `${CODEX_HOME:-~/.codex}/auth.json`. If plugin-owned auth does not exist, the plugin automatically uses this file; no import is required.

Choose how to set up plugin-owned auth:

```bash
# Perform a new OAuth login and save its credentials for this plugin
llm codex login [--device-code]

# Reuse an existing Codex CLI login by copying its current credentials
llm codex import

# Import an explicit local Codex auth file
llm codex import --path /path/to/auth.json

# Import a remote access-token snapshot (the trailing colon selects SCP)
llm codex import --path hostname:
llm codex import --path user@hostname:
```

`login` performs a new OAuth flow. A local `import` performs no login: it copies the current Codex CLI tokens into `auth-codex.json`, so later plugin refreshes update the plugin's copy instead of the Codex CLI file. Import creates separate storage, not a fresh OAuth authorization. It is useful when you are already logged in with Codex CLI but do not want the plugin to keep writing to its auth file. Local imports refuse to overwrite existing plugin-owned auth; run `llm codex logout` first if you intend to replace it.

An import target ending in `:` uses the system `scp` executable to copy the fixed remote file `~/.codex/auth.json`. Arbitrary remote paths and remote `CODEX_HOME` discovery are not supported. The machine running LLM must have `scp` installed and SSH configured for the target; host-key, password, and key-passphrase prompts use the current terminal. The downloaded JSON is validated in a temporary directory before plugin auth is written, and temporary files are always removed.

SCP imports deliberately discard the remote refresh token and store only a non-refreshable snapshot (`login_type: "scp"`). The access token is used until its JWT expiry. If the expiry cannot be decoded, the token is sent unchanged so the backend can accept or reject it. Once a decoded expiry has passed, commands report that the SCP import must be repeated; `llm codex refresh` never refreshes an SCP snapshot.

Repeating an SCP import can safely replace existing plugin auth without a logout only when the existing auth has no refresh token and has a decodable, expired access-token expiry, or when it is an SCP snapshot and the downloaded token expires later (for example, after `llm codex refresh` on the source host). The check of the existing auth happens before `scp` runs. Otherwise the command identifies the existing auth file and asks you to inspect it with `llm codex status`; remove it with `llm codex logout` only when replacement is intended. A failed SCP transfer or invalid download leaves the existing snapshot untouched. If plugin auth changes while the transfer is running, installation is aborted rather than overwriting the newer auth.

OAuth login, local imports, and borrowed Codex CLI auth refresh automatically when the access token expires within 2 hours and a command needs it (prompts, `llm codex status`, `llm codex usage`), and on demand with `llm codex refresh`. A token issued with a lifetime of less than 4 hours (twice the window) refreshes at half its lifetime instead, so it cannot cause a refresh on every call; `login`, `refresh` and a local `import` print a warning for such a token. For an import, only the token's `iat` claim gives its issued lifetime, so an old token with little time left causes no warning. `llm codex status` shows `access_token lifetime`. Refreshing rotates the refresh token. In borrowed mode this modifies the file shared with Codex CLI and can briefly disrupt a simultaneous CLI session; the plugin prints a warning. `llm codex status` shows the active source and `refreshable: yes/no`.

`llm codex logout` only deletes the local plugin-owned auth file, making Codex CLI auth the fallback again. It does not contact an API, revoke a token, or alter a remote machine, and routine re-import of an expired SCP snapshot does not require it.

## Plugin commands

```bash
llm codex login [--device-code]  # create plugin-owned auth with OAuth
llm codex import                 # copy Codex CLI auth into plugin-owned auth
llm codex import --path PATH     # copy an explicit local auth file
llm codex import --path HOST:    # SCP HOST:~/.codex/auth.json as a snapshot
llm codex --version              # show the plugin version
llm codex status                 # show the version, active source and refreshability; refreshes a token near expiry
llm codex refresh                # refresh the active source
llm codex usage                  # show current Codex plan usage
llm codex logout                 # delete local plugin-owned auth only
```

`llm codex status` exits with 0 when the credentials are usable for a prompt. It exits with 1 when no auth is found, the auth file is invalid, a necessary refresh fails, or a non-refreshable token has expired. The stored state stays on stdout, and the error message goes to stderr:

```bash
llm codex status >/dev/null 2>&1 || llm codex login
```

## Usage

List available models:

```bash
llm models -q codex
```

Models are discovered from the Codex API and combined with known hidden/fallback slugs. Availability depends on your plan; a listed fallback may still fail at request time. Discovery is cached for 24 hours in `codex_models.json` in LLM's user config directory; delete it to force a re-fetch. Discovery never refreshes the token, because it runs in every `llm` process that loads models; with an expired token it uses the cache until a command such as a prompt refreshes the token.

`codex/gpt-6-astra` is included as a fallback, so it is available for selection
even when the cached discovery list does not include it. Access depends on your
account and the rollout; see [OpenAI's Codex model documentation](https://learn.chatgpt.com/docs/models#gpt-6-astra).

```bash
llm -m codex/gpt-6-astra "Review this code"
llm -m codex/gpt-6-astra -o reasoning_effort max "Analyze this difficult problem"
```

Run a prompt and optionally set Responses API verbosity:

```bash
llm -m codex/gpt-5.6-luna "Hello"
llm -m codex/gpt-5.6-terra -o verbosity low "Summarize this"
```

Image attachments (`-a image.png`) are sent at low detail to limit token use.

## Fast mode and service tiers

Select Fast mode with `-o service_tier fast` (an alias for `priority`):

```bash
llm -m codex/gpt-6.1-sol -o service_tier fast "Review this code"

# Save Fast mode as the default for this model
llm models options set codex/gpt-6.1-sol service_tier priority

# Override the saved setting for one request with standard processing
llm -m codex/gpt-6.1-sol -o service_tier default "Explain this function"

# Remove the saved default
llm models options clear codex/gpt-6.1-sol service_tier
```

Fast mode requests faster processing of the same model at higher ChatGPT credit
consumption. See [OpenAI's Codex speed documentation](https://learn.chatgpt.com/docs/agent-configuration/speed)
for current availability and credit rates.

`service_tier` accepts `auto`, `default`, `flex`, `scale`, `priority`, `fast`,
and `ultrafast`. The plugin sends `fast` as `priority` and forwards the other
values unchanged. These values are validated locally; support depends on the
Codex backend, model, and account. Unsupported tiers retain the backend's error;
the plugin does not retry with another tier. When no option or saved default is
set, the plugin omits `service_tier`, preserving the backend's default behavior.
Reasoning effort is configured separately.

## Reasoning

Codex models are reasoning models. Visible reasoning summaries stream to
standard error while a response runs; hide them with `-R`/`--hide-reasoning`.
Customize the summary detail level with `-o reasoning_summary auto|concise|detailed`
(defaults to `auto`):

```bash
llm -m codex/gpt-5.6-luna -o reasoning_summary concise "Explain quantum computing"
```

Reasoning effort can also be adjusted with `-o reasoning_effort low|medium|high|xhigh|max`.
Supported levels depend on the model; GPT-6 Astra supports all five.

```bash
llm -m codex/gpt-5.6-luna -o reasoning_effort high "Solve this puzzle"
```

Requests run stateless (`store: false`), so the plugin asks the API for
encrypted reasoning items and echoes them back on later turns. The model keeps
its chain of thought across tool calls and continued conversations
(`llm -c`, `llm chat -c`).

## Structured output

`--schema` is sent as a non-strict JSON schema (`strict: false`), as LLM's
built-in OpenAI models do. In this mode the backend does not require
`additionalProperties: false` or each property in `required`, so schemas from
LLM work as they are. The output is not guaranteed to match the schema.

```bash
llm -m codex/gpt-6-luna --schema 'name, age int' "Invent a dog"
```

With tools (`-T`, `--functions`), LLM 0.37 and later send the schema with each
request of the tool chain, so the final answer also follows it. Earlier LLM
versions send it only with the first request.

## Prompt caching

The Codex backend reuses the cached prefix of an earlier prompt only for
requests with the same cache key. It takes the key from the `session-id`
request header; without that header it gives each request a random key, and
no request gets cached input tokens. The plugin sends the key as the
`session-id` header and as `prompt_cache_key`:

- By default, the key is the LLM conversation ID. Continued conversations
  (`llm -c`, `llm chat`) and tool call chains reuse the cache of their earlier
  requests.
- `-o prompt_cache_key NAME` sets the key. The key is a header value, so it
  must be printable ASCII text without leading or trailing spaces. Use the
  same name to share the cache between separate conversations, for example
  for questions about one long fragment:

```bash
llm -m codex/gpt-5.6-luna -o prompt_cache_key big-doc -f big-doc.md "First question"
llm -m codex/gpt-5.6-luna -o prompt_cache_key big-doc -f big-doc.md "Second question"
```

LLM does not keep options between prompts. A continued prompt (`llm -c`)
without the option sends the conversation ID as the key, and it does not use
the prefix cached under `NAME`. Repeat the option on each continued prompt:

```bash
llm -c -o prompt_cache_key big-doc "Follow-up question"
```

`llm chat -o prompt_cache_key NAME` applies the key to each prompt of that
chat session.

In Python, `model.prompt()`, `Response.reply()`, and
`model.prompt(messages=...)` have no conversation and do not repeat the
options of earlier prompts. Without the `prompt_cache_key` option, the plugin
sends no key for them, and they get no cached input tokens. Pass the option
on each such prompt, or use `conversation.prompt()`:

```python
response = model.prompt("First question", prompt_cache_key="big-doc")
reply = response.reply("Second question", options={"prompt_cache_key": "big-doc"})
```

This behavior can change in a later release, for example to a key derived
from the stable start of the request.

Cached input tokens show in the token usage (`-u`) and in `llm logs --json`
as `token_details` `{"input_tokens_details": {"cached_tokens": N}}`. In
`llm logs --json`, `options_json` shows a `prompt_cache_key` option, and
`response_json` shows the key that the backend used as `prompt_cache_key`.
The plugin removes the per-item `attribution` breakdown of the usage from
`response_json` and from the token details. Caching is best effort: a request
with a matching prefix can still miss the cache.

## Web search

OpenAI's server-side search (it runs on OpenAI's servers, not locally) is
available as a server-side tool using the same `WebSearch` class as LLM's
built-in OpenAI models:

```bash
llm -m codex/gpt-5.6-luna -T WebSearch "What happened in AI news today?"
llm -m codex/gpt-5.6-luna -T 'WebSearch(external_web_access=True)' "Latest stable Python release?"
llm -m codex/gpt-5.6-luna -T 'WebSearch(allowed_domains=["python.org"], search_context_size="high")' "Recent Python changes"
```

`external_web_access` requests live internet access instead of the cached
index. Run `llm tools -m codex/gpt-5.6-luna` to see every constructor
argument, including domain filters, user location, and image search.
Conversations continued with `llm -c` restore the configured tool
automatically. The tool can also open a given URL, GitHub pages included.
Searches, page opens and searches inside a page are recorded in the
conversation log as server-executed `web_search` tool calls, with the action
type `search`, `open_page` or `find_in_page` in the arguments; when the
final response payload carries more complete search data than the stream
did, the recorded values are refreshed from it. Raw provider specifications
also work, for server-side tools the plugin does not know about yet:

```bash
llm -m codex/gpt-5.6-luna -T 'ServerSideTool({"type": "web_search"})' "..."
```

The older option-based form is still supported and remains the way to set a
per-model default:

```bash
llm -m codex/gpt-5.6-luna -o web_search 1 -o web_search_live 1 "Latest stable Python release?"
llm models options set codex/gpt-5.6-luna web_search 1
```

`web_search_live` maps to `external_web_access` and
`web_search_context_size` to `search_context_size`. An explicit `-T
WebSearch` tool takes precedence over the option-based form. Availability
depends on the plan and model.

## Development

```bash
uv run pytest
uv run llm plugins
uv run llm codex status
```

## Releasing

1. Finish and verify the feature/fix commits.
2. Test with the newest dependency versions that `pyproject.toml` allows:
   `uv lock --upgrade && uv run pytest`. `uv.lock` is not committed, so CI
   resolves the dependencies again on each run; a local `uv.lock` keeps its
   versions until `--upgrade`.
3. Bump `pyproject.toml` and commit it separately. The commit body is the
   start of the release notes:
   `git add pyproject.toml && git commit -m "bump: v0.5.0" -m "<release info>"`.
4. Tag (lightweight) and push: `git tag v0.5.0 && git push origin main v0.5.0`.

The pushed `v*` tag starts `.github/workflows/publish.yml`: tests, a check that
the tag is `vX.Y.Z` and equal to the `pyproject.toml` version, PyPI
publication, then the GitHub release. No local `gh` is necessary. The release
notes are the body of the bump commit, the subjects of the commits since the
previous tag, and a compare link.

If `publish.yml` fails before PyPI publication, remove the tag
(`git push origin :refs/tags/v0.5.0 && git tag -d v0.5.0`), fix, tag and push
again. If only the release job fails, re-run it in GitHub Actions.
