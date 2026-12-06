import { LlmAgent, SequentialAgent } from '@google/adk';
import { mistral } from './model';

const placeFinder = new LlmAgent({
  name: 'PlaceFinderAgent',
  model: mistral,
  description: 'Suggests top places to visit.',
  instruction:
    'Given the user trip request, list the 5 best places to visit. ' +
    'Output a short numbered list, place names with one line each.',
  outputKey: 'places',
});

const hotelFinder = new LlmAgent({
  name: 'HotelFinderAgent',
  model: mistral,
  description: 'Suggests hotels near the places.',
  instruction:
    'Here are the places chosen for the trip:\n{places}\n\n' +
    'Suggest 3 hotels (budget, mid-range, luxury) that are convenient for these places. ' +
    'One line each, include the area.',
  outputKey: 'hotels',
});

const itinerary = new LlmAgent({
  name: 'ItineraryAgent',
  model: mistral,
  description: 'Builds the final itinerary.',
  instruction:
    'Create a day-by-day itinerary for the trip the user asked for.\n' +
    'Places:\n{places}\n\nHotels:\n{hotels}\n\n' +
    'Format: Day 1, Day 2, ... with morning / afternoon / evening. Keep it concise.',
  outputKey: 'itinerary',
});

export const rootAgent = new SequentialAgent({
  name: 'TravelPlannerPipeline',
  description: 'Finds places, then hotels, then builds an itinerary.',
  subAgents: [placeFinder, hotelFinder, itinerary],
});
