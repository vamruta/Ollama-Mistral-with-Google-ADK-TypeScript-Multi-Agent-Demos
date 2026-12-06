import { BaseLlm, BaseLlmConnection, LlmRequest, LlmResponse } from '@google/adk';
import type { Content, Part } from '@google/genai';
import {
  Ollama,
  type ChatRequest,
  type Message as OllamaMessage,
  type Tool as OllamaTool,
} from 'ollama';

interface ToolDeclaration {
  name?: string;
  description?: string;
  parameters?: JSONSchema;
}

interface JSONSchema {
  type?: string;
  properties?: Record<string, JSONSchema>;
  [key: string]: unknown;
}

export class OllamaModel extends BaseLlm {
  private readonly baseURL: string;
  private readonly ollama: Ollama;

  constructor(modelName: string = 'mistral', baseURL: string = 'http://localhost:11434') {
    super({ model: modelName });
    this.baseURL = baseURL.replace(/\/v1\/?$/, '').replace(/\/+$/, '');
    const apiKey = process.env.OLLAMA_API_KEY;
    this.ollama = new Ollama({
      host: this.baseURL,
      ...(apiKey ? { headers: { Authorization: `Bearer ${apiKey}` } } : {}),
    });
  }

  connect(): Promise<BaseLlmConnection> {
    throw new Error('Live connections are not supported for OllamaModel');
  }

  async *generateContentAsync(
    llmRequest: LlmRequest,
    stream: boolean = false
  ): AsyncGenerator<LlmResponse, void> {
    this.maybeAppendUserContent(llmRequest);

    const tools = this.extractTools(llmRequest);
    const messages: OllamaMessage[] = [];
    let systemInstruction = this.extractSystemInstruction(
      llmRequest.config?.systemInstruction
    );
    if (tools?.length) {
      const toolHint =
        'When calling a tool, invoke the tool function directly with no surrounding prose or placeholder syntax; wait for tool results before writing your final answer.';
      systemInstruction = systemInstruction
        ? `${systemInstruction}\n\n${toolHint}`
        : toolHint;
    }
    if (systemInstruction) {
      messages.push({ role: 'system', content: systemInstruction });
    }
    messages.push(...this.convertToOllamaMessages(llmRequest.contents));
    const temperature =
      llmRequest.config?.temperature ?? (tools?.length ? 0 : undefined);
    const options = temperature !== undefined ? { temperature } : undefined;

    if (stream) {
      const streamRequest: ChatRequest & { stream: true } = {
        model: this.model,
        messages,
        stream: true,
        ...(options ? { options } : {}),
        ...(tools ? { tools } : {}),
      };

      const response = await this.ollama.chat(streamRequest);
      let fullText = '';
      let emittedToolCalls = false;

      for await (const part of response) {
        if (part.message?.tool_calls?.length) {
          emittedToolCalls = true;
          const toolCallParts: Part[] = part.message.tool_calls.map((tc) => ({
            functionCall: {
              name: tc.function.name,
              args: tc.function.arguments,
            },
          }));
          yield {
            content: { role: 'model', parts: toolCallParts },
          } as LlmResponse;
        }

        if (part.message?.content) {
          fullText += part.message.content;
          yield {
            content: {
              role: 'model',
              parts: [{ text: part.message.content }],
            },
            partial: true,
          } as LlmResponse;
        }
      }

      if (fullText && !emittedToolCalls) {
        const fallbackCalls = this.extractFallbackToolCalls(fullText, tools);
        if (fallbackCalls.length > 0) {
          yield {
            content: { role: 'model', parts: fallbackCalls },
          } as LlmResponse;
        } else {
          yield {
            content: {
              role: 'model',
              parts: [{ text: fullText }],
            },
            partial: false,
          } as LlmResponse;
        }
      }
      return;
    }

    const nonStreamRequest: ChatRequest & { stream: false } = {
      model: this.model,
      messages,
      stream: false,
      ...(options ? { options } : {}),
      ...(tools ? { tools } : {}),
    };

    const response = await this.ollama.chat(nonStreamRequest);
    const parts: Part[] = [];

    if (response.message?.tool_calls?.length) {
      for (const tc of response.message.tool_calls) {
        parts.push({
          functionCall: {
            name: tc.function.name,
            args: tc.function.arguments,
          },
        });
      }
    }

    if (response.message?.content) {
      if (parts.length === 0) {
        const fallbackCalls = this.extractFallbackToolCalls(
          response.message.content,
          tools
        );
        if (fallbackCalls.length > 0) {
          parts.push(...fallbackCalls);
        } else {
          parts.push({ text: response.message.content });
        }
      } else {
        parts.push({ text: response.message.content });
      }
    }

    yield {
      content: {
        role: 'model',
        parts: parts.length ? parts : [{ text: '' }],
      },
    } as LlmResponse;
  }

  private extractFallbackToolCalls(
    text: string,
    tools: OllamaTool[] | undefined
  ): Part[] {
    if (!tools?.length || !text) return [];
    const allowedNames = new Set(
      tools.map((t) => t.function?.name).filter((n): n is string => Boolean(n))
    );
    const parts: Part[] = [];
    const seen = new Set<string>();

    // Match JSON arrays or objects embedded in text when Mistral mixes prose with tool JSON
    const candidates = text.match(/\[\s*\{[\s\S]*?\}\s*\]|\{\s*"name"\s*:[\s\S]*?\}\s*\}/g) ?? [];
    for (const raw of candidates) {
      try {
        const parsed = JSON.parse(raw);
        const items = Array.isArray(parsed) ? parsed : [parsed];
        for (const item of items) {
          if (
            item &&
            typeof item === 'object' &&
            typeof item.name === 'string' &&
            allowedNames.has(item.name) &&
            item.arguments &&
            typeof item.arguments === 'object'
          ) {
            const key = `${item.name}:${JSON.stringify(item.arguments)}`;
            if (!seen.has(key)) {
              seen.add(key);
              parts.push({
                functionCall: {
                  name: item.name,
                  args: item.arguments as Record<string, unknown>,
                },
              });
            }
          }
        }
      } catch {
        // Ignore non-JSON snippets
      }
    }
    return parts;
  }

  private extractSystemInstruction(systemInstruction: unknown): string {
    if (!systemInstruction) return '';
    if (typeof systemInstruction === 'string') return systemInstruction;
    if (typeof systemInstruction === 'object' && 'parts' in systemInstruction) {
      const parts = (systemInstruction as Content).parts ?? [];
      return parts
        .filter((p): p is Part & { text: string } => typeof p.text === 'string')
        .map((p) => p.text)
        .join('\n');
    }
    return '';
  }

  private extractTools(llmRequest: LlmRequest): OllamaTool[] | undefined {
    const rawTools = llmRequest.config?.tools;
    if (!rawTools?.length) return undefined;

    const declarations = rawTools.flatMap((t: unknown) => {
      if (typeof t === 'object' && t !== null) {
        if ('functionDeclarations' in t && Array.isArray(t.functionDeclarations)) {
          return t.functionDeclarations as ToolDeclaration[];
        }
        if ('function_declarations' in t && Array.isArray(t.function_declarations)) {
          return t.function_declarations as ToolDeclaration[];
        }
      }
      return [];
    });

    const valid = declarations.filter(
      (decl): decl is ToolDeclaration & { name: string } => Boolean(decl.name)
    );
    if (!valid.length) return undefined;

    return valid.map((decl) => ({
      type: 'function',
      function: {
        name: decl.name,
        description: decl.description ?? '',
        parameters: this.sanitizeSchema(decl.parameters) as OllamaTool['function']['parameters'],
      },
    }));
  }

  private convertToOllamaMessages(contents: Content[]): OllamaMessage[] {
    return contents.flatMap((content) => {
      const role = content.role === 'model' ? 'assistant' : (content.role ?? 'user');
      const parts = content.parts ?? [];

      const functionResponses = parts.filter((p) => p.functionResponse);
      if (functionResponses.length > 0) {
        return functionResponses.map((p) => ({
          role: 'tool',
          tool_name: p.functionResponse?.name,
          content: JSON.stringify(p.functionResponse?.response ?? {}),
        }));
      }

      const text = parts
        .filter((p): p is Part & { text: string } => typeof p.text === 'string' && !p.thought)
        .map((p) => p.text)
        .join('\n');

      const toolCalls = parts
        .filter((p) => p.functionCall)
        .map((p) => ({
          function: {
            name: p.functionCall!.name ?? '',
            arguments: (p.functionCall!.args ?? {}) as Record<string, unknown>,
          },
        }));

      if (!text && toolCalls.length === 0) return [];

      const message: OllamaMessage = { role, content: text };
      if (toolCalls.length > 0) {
        message.tool_calls = toolCalls;
      }
      return [message];
    });
  }

  private sanitizeSchema(schema: JSONSchema | undefined): JSONSchema | undefined {
    if (!schema || typeof schema !== 'object') return schema;
    if (Array.isArray(schema)) {
      return schema.map((item) =>
        this.sanitizeSchema(item as JSONSchema)
      ) as unknown as JSONSchema;
    }

    const sanitized: JSONSchema = { ...schema };
    if (typeof sanitized.type === 'string') {
      sanitized.type = sanitized.type.toLowerCase();
    }
    if (sanitized.properties && typeof sanitized.properties === 'object') {
      const props: Record<string, JSONSchema> = {};
      for (const [k, v] of Object.entries(sanitized.properties)) {
        props[k] = this.sanitizeSchema(v) as JSONSchema;
      }
      sanitized.properties = props;
    }
    for (const key of Object.keys(sanitized)) {
      if (key !== 'type' && key !== 'properties' && typeof sanitized[key] === 'object') {
        sanitized[key] = this.sanitizeSchema(sanitized[key] as JSONSchema);
      }
    }
    return sanitized;
  }
}

export const mistral = new OllamaModel('mistral');
