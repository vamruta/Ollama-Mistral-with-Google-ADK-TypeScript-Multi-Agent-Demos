import { FunctionTool, LlmAgent } from '@google/adk';
import { z } from 'zod';
import { mistral } from './model';

const TIMEZONES: Record<string, string> = {
  tokyo: 'Asia/Tokyo',
  kyoto: 'Asia/Tokyo',
  london: 'Europe/London',
  paris: 'Europe/Paris',
  'new york': 'America/New_York',
  delhi: 'Asia/Kolkata',
  mumbai: 'Asia/Kolkata',
  ahmedabad: 'Asia/Kolkata',
  gandhinagar: 'Asia/Kolkata',
  sydney: 'Australia/Sydney',
};

const getCurrentTime = new FunctionTool({
  name: 'get_current_time',
  description: 'Returns the current local time in a given city.',
  parameters: z.object({
    city: z.string().describe('City name, e.g. Tokyo'),
  }),
  execute: ({ city }) => {
    const tz = TIMEZONES[city.trim().toLowerCase()];
    if (!tz) {
      return { status: 'error', message: `No timezone known for "${city}".` };
    }
    const time = new Intl.DateTimeFormat('en-US', {
      timeZone: tz,
      dateStyle: 'full',
      timeStyle: 'long',
    }).format(new Date());
    return { status: 'success', city, time };
  },
});

export const rootAgent = new LlmAgent({
  name: 'time_agent',
  model: mistral,
  description: 'Tells the current time in a city.',
  instruction:
    'You are a helpful assistant. When asked for the time in a city, ' +
    'ALWAYS call the get_current_time tool, then answer in one short sentence.',
  tools: [getCurrentTime],
});
