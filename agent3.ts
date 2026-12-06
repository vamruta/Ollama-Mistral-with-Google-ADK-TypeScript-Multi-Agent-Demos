import { FunctionTool, LlmAgent, ParallelAgent, SequentialAgent } from '@google/adk';
import { z } from 'zod';
import { mistral } from './model';

// GOOGLE_SEARCH grounding is a Gemini-only built-in tool and does NOT work with
// Ollama. This FunctionTool replaces it using Wikipedia's free, keyless API.
const webLookup = new FunctionTool({
  name: 'web_lookup',
  description:
    'Looks up background information on a topic from Wikipedia. ' +
    'Use short, specific queries like "Climate of London" or "Culture of Japan".',
  parameters: z.object({
    query: z.string().describe('Search query'),
  }),
  execute: async ({ query }) => {
    try {
      const url =
        'https://en.wikipedia.org/w/api.php?action=query&format=json&origin=*' +
        '&generator=search&gsrlimit=2&prop=extracts&exintro=1&explaintext=1' +
        '&exchars=1200&gsrsearch=' + encodeURIComponent(query);
      const res = await fetch(url);
      const data: any = await res.json();
      const pages = Object.values(data?.query?.pages ?? {}) as any[];
      if (!pages.length) return { status: 'error', message: 'No results.' };
      return {
        status: 'success',
        results: pages.map((p) => ({ title: p.title, summary: p.extract })),
      };
    } catch (e) {
      return { status: 'error', message: String(e) };
    }
  },
});

const weather = new LlmAgent({
  name: 'WeatherResearcher',
  model: mistral,
  description: 'Researches typical weather for the destination and month.',
  instruction:
    'Find the typical weather for the destination and month in the user request. ' +
    'Call web_lookup (e.g. "Climate of <city>"), then summarize in 3 bullet points.',
  tools: [webLookup],
  outputKey: 'weather_research',
});

const customs = new LlmAgent({
  name: 'LocalCustomsResearcher',
  model: mistral,
  description: 'Researches local customs and etiquette.',
  instruction:
    'Find key local customs and etiquette for the destination in the user request. ' +
    'Call web_lookup (e.g. "Culture of <country>"), then summarize in 3 bullet points.',
  tools: [webLookup],
  outputKey: 'customs_research',
});

const packing = new LlmAgent({
  name: 'PackingListResearcher',
  model: mistral,
  description: 'Suggests a packing list.',
  instruction:
    'Suggest a practical packing list (6-8 items) for the destination and month ' +
    'in the user request. Use web_lookup if you need climate info.',
  tools: [webLookup],
  outputKey: 'packing_research',
});

const researchTeam = new ParallelAgent({
  name: 'TripResearchTeam',
  description: 'Runs weather, customs and packing research at the same time.',
  subAgents: [weather, customs, packing],
});

const synthesis = new LlmAgent({
  name: 'TripBriefingSynthesisAgent',
  model: mistral,
  description: 'Combines all research into one briefing.',
  instruction:
    'Write a friendly trip briefing using ONLY the research below.\n\n' +
    'WEATHER:\n{weather_research}\n\n' +
    'LOCAL CUSTOMS:\n{customs_research}\n\n' +
    'PACKING:\n{packing_research}\n\n' +
    'Use three short sections with headings, then a one-line summary.',
});

export const rootAgent = new SequentialAgent({
  name: 'TripBriefingPipeline',
  description: 'Parallel research followed by a synthesized briefing.',
  subAgents: [researchTeam, synthesis],
});
