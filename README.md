# Google ADK TypeScript Multi-Agent Demos with Ollama (Mistral)

Three progressive agent demos built with the Google Agent Development Kit (ADK) for TypeScript, running fully locally on **Ollama + Mistral**. No Gemini API key or Google account needed.

This is a port of the original Gemini-based demos. The agent structure is unchanged; only the model layer was swapped.

## Project Structure

- **`model.ts`**: Custom `OllamaModel` class (extends ADK's `BaseLlm`) and the shared `mistral` instance used by every agent. Talks to Ollama through the official `ollama` npm package.
- **`agent.ts`**: Single `LlmAgent` with a Zod-validated `FunctionTool` (`get_current_time`).
- **`agent2.ts`**: `SequentialAgent` travel planner (`PlaceFinderAgent` -> `HotelFinderAgent` -> `ItineraryAgent`), passing state via `outputKey`.
- **`agent3.ts`**: `ParallelAgent` trip research (`WeatherResearcher`, `LocalCustomsResearcher`, `PackingListResearcher`) followed by `TripBriefingSynthesisAgent`. Uses a `web_lookup` function tool (Wikipedia) in place of Gemini's `GOOGLE_SEARCH`.
- **`package.json`**: Dependencies, pinned to the ADK 0.6.1 line.
- **`docs/`**: Screenshots used in this README.

## Prerequisites

- Node.js v20+
- [Ollama](https://ollama.com/) installed and running
- The Mistral model: `ollama pull mistral`

## Setup

1. Pull the model and make sure Ollama is running (the desktop app does this automatically; otherwise run `ollama serve`):

   ```bash
   ollama pull mistral
   curl http://localhost:11434/api/tags    # should list mistral
   ```

2. Install dependencies:

   ```bash
   npm install
   ```

   On Windows PowerShell, if `npm` is blocked by the execution policy:

   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
   ```

No `.env` file is required. Optionally set `OLLAMA_API_KEY` if you point the model at a hosted Ollama endpoint that needs a bearer token.

## Running the Agents

### CLI

```bash
npx adk run agent.ts
npx adk run agent2.ts
npx adk run agent3.ts
```

### ADK Web UI

```bash
npx adk web
```

Open `http://localhost:8000` and pick the agent from the dropdown (`agent`, `agent2` or `agent3`).

> `adk web` scans every `.ts` file in the folder, so it also logs `Failed to load agent 'model'`. This is harmless: `model.ts` is a helper, not an agent.

## Example Prompts

- **`agent.ts`:** `What is the current time in Tokyo?`
- **`agent2.ts`:** `Plan a 3-day trip to Kyoto for first-time visitors.`
- **`agent3.ts`:** `Prepare a trip briefing for London in October.`

## Demo

### `agent2.ts`: sequential travel planner (Kyoto)

Prompt: `Plan a 3-day trip to Kyoto, Japan.` Three agents run in order: places, then hotels, then a day-by-day itinerary, each reading the previous agent's output from session state.

![agent2 sequential travel planner output for a 3-day Kyoto trip using Sequential-workflow](docs/Sequential-workflow.jpeg)

### `agent3.ts`: parallel trip research (Lisbon)

Prompt: `I'm planning a trip to Lisbon, Portugal in October.` The three researchers run in parallel, each calling the `web_lookup` (Wikipedia) tool. The synthesis agent then combines their results into one briefing. The coloured avatars are the different parallel agents.

![agent3 parallel research with web_lookup tool calls and final Lisbon trip briefing using Parallel-workflow](docs/Parallel-workflow.jpeg)

## Changing the Model or Host

Everything is configured in the last line of `model.ts`:

```ts
export const mistral = new OllamaModel('mistral');                          // localhost:11434
// export const mistral = new OllamaModel('llama3.1');                      // different model
// export const mistral = new OllamaModel('mistral', 'http://192.168.1.10:11434'); // remote host
```

A trailing `/v1` on the host is stripped automatically, because the `ollama` client uses its own `/api/chat` path.

## How the Ollama Integration Works

`OllamaModel` implements `generateContentAsync` and:

- Converts ADK `Content`/`Part` messages to Ollama chat messages (including tool calls and tool results).
- Converts ADK function declarations into Ollama tool definitions.
- Sets temperature to 0 when tools are present, for more reliable tool calling.
- Adds a short system hint telling the model to call tools directly.
- Falls back to parsing tool-call JSON out of plain text, since Mistral sometimes writes the call as text instead of using the structured field.
- Supports both streaming and non-streaming responses. Live/bidirectional connections are not supported.

## Changes vs. the Gemini Version

| Original | This version |
| --- | --- |
| `model: 'gemini-...'` | `model: mistral` (from `model.ts`) |
| `GEMINI_API_KEY` in `.env` | Not needed |
| `GOOGLE_SEARCH` grounding (agent3) | `web_lookup` FunctionTool using Wikipedia |
| `@google/adk` latest | Pinned to `0.6.1` (see below) |

## Notes and Troubleshooting

- **Version pinning:** `@google/adk` and `@google/adk-devtools` are pinned to `0.6.1`, and `overrides` pins `@opentelemetry/api` to `1.9.0` to avoid an `ERESOLVE` conflict. Don't use `--legacy-peer-deps`; it skips peer packages ADK needs at load time.
- **Unused dependencies:** `@yagolopez/adk-utils` and `ai` are no longer imported (the custom `model.ts` replaced them). You can remove them with `npm uninstall @yagolopez/adk-utils ai`. Keep ADK pinned to `0.6.1` unless you re-test `model.ts` against a newer version.
- **`404 page not found`:** the host URL is wrong or Ollama isn't running. Check `curl http://localhost:11434/api/tags`.
- **`model 'mistral' not found`:** run `ollama pull mistral`.
- **Tool not called:** try `llama3.1` or `qwen2.5`, which are generally stronger at tool calling than Mistral 7B.
- **`agent3` is slow:** it makes at least four model calls (three in parallel), which is heavy for a local 7B model on CPU.
- **`tsc --noEmit` prints help text:** add a `tsconfig.json` (not needed for `adk web`/`adk run`).
