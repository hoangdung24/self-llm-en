---
title: "Qwen3-Think Explained"
description: "How Qwen3 thinking budget and thinking mode switching work, with the Jinja chat template that drives it."
---

In this Qwen3 update, support for several thinking modes is one of the core highlights. Qwen3 can think deeply in thinking mode, and it can give a quick response in non-thinking mode. More importantly, the combination of these two modes strengthens the stable and efficient "thinking budget" control of Qwen3. As the figure below shows, as the thinking budget rises, the model score on the evaluation set also rises. In this way, a user can assign a different budget for a different task difficulty. This gives a better balance between speed and performance.

So how are the **thinking budget** and the **thinking mode switch** implemented?

![Thinking budget curve](/images/qwen3/07-01.webp)

## Thinking budget principle

On the Qwen Chat web version [chat.qwen.ai](chat.qwen.ai), the thinking budget of deep thinking is **adjustable**. The granularity is 1024 tokens, and the maximum is 38912 tokens, which is 38 * 1024 tokens, as the figure below shows.

![Thinking budget adjustment](/images/qwen3/07-02.webp)

Before we explain the thinking budget adjustment, let us look at an example. The figure below shows Qwen3-235B-A22B answering a question with a thinking budget of 1024 tokens. (To let Qwen3 think to 1024 tokens or more, a Markov chain related question is used here.)

![Thinking budget example](/images/qwen3/07-03.webp)

In the figure above, Qwen3 stops its thinking process the moment it reaches the thinking budget limit. So it is hard not to believe that the thinking budget works like this: **count the tokens during the thinking process (after \<think\>), and when the count reaches the thinking budget limit, stop thinking at once (force a cutoff), then append \</think\> to enter the output stage**.

## Thinking mode switch

Finally, the principle of the Qwen3 thinking mode switch. This part is fairly clear. You can see it in the `chat_template` in the `tokenizer_config.json` of Qwen3. The Jinja format Qwen3 chat template is shown below.

<details><summary>Full Jinja format Qwen3 chat template</summary>

```jinja=
{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\n\n' }}
    {%- endif %}
    {{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set content = message.content %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is defined and message.reasoning_content is not none %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in message.content %}
                {%- set content = message.content.split('</think>')[-1].lstrip('\n') %}
                {%- set reasoning_content = message.content.split('</think>')[0].rstrip('\n').split(' thinking')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- if loop.index0 > ns.last_query_index %}
            {%- if loop.last or (not loop.last and reasoning_content) %}
                {{- '<|im_start|>' + message.role + '\n thinking\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
            {%- else %}
                {{- '<|im_start|>' + message.role + '\n' + content }}
            {%- endif %}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- if tool_call.function %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>\n{"name": "' }}
                {{- tool_call.name }}
                {{- '", "arguments": ' }}
                {%- if tool_call.arguments is string %}
                    {{- tool_call.arguments }}
                {%- else %}
                    {{- tool_call.arguments | tojson }}
                {%- endif %}
                {{- '}\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- message.content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- ' thinking\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}
```

</details>

Let us look at the last few lines, the `add_generation_prompt` part.

```jinja
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- ' thinking\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}
```

The code above is the `add_generation_prompt` part. You can see that if `enable_thinking` is passed in and is false, the model appends ` thinking\n\n</think>\n\n` after `<|im_start|>assistant\n` to end thinking and enter the output stage directly.

Let us look at how QwQ behaves at `add_generation_prompt`, to understand the Qwen3 thinking mode switch logic better.

```jinja
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n thinking\n\n' }}
{%- endif %}
```

You can see that QwQ appends an extra \<think\> to force the model into the thinking stage. Qwen3 appends ` thinking\n\n</think>\n\n` to tell the model that the thinking stage has nothing, but the thinking stage is over, and it must enter the final output stage. This is how the thinking mode switch works.
