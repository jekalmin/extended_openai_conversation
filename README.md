# Extended OpenAI Conversation

[![hacs_badge](https://img.shields.io/badge/HACS-Custom-orange.svg)](https://github.com/hacs/integration)
[![GitHub Release](https://img.shields.io/github/v/release/shopsD/extended_openai_conversation)](https://github.com/shopsD/extended_openai_conversation/releases)

This is custom component of Home Assistant.

This fork of [jekalmin/extended_openai_conversation](https://github.com/jekalmin/extended_openai_conversation)
brings together upstream changes and features developed in
[Extended OpenAI Conversation 2](https://github.com/shopsD/extended-openai-conversation-2).

Derived from
[OpenAI Conversation](https://www.home-assistant.io/integrations/openai_conversation/)
with some new features such as call-service.

📚 **[Documentation](https://extended-openai-conversation.mintlify.app)**
_(hosted by the original project; generally still accurate, but may not reflect
fixes made here)_

## Additional Features

- Ability to call service of Home Assistant
- Ability to create automation
- Ability to get data from external API or web page
- Ability to retrieve state history of entities
- Option to pass the current user's name to OpenAI via the user message context
- Ability to call MCP Servers and filter what servers and tools are available to each agent

## How it works

Extended OpenAI Conversation uses OpenAI API's feature of
[function calling](https://platform.openai.com/docs/guides/function-calling) to
call service of Home Assistant.

Since OpenAI models already know how to call service of Home Assistant in
general, you just have to let model know what devices you have by
[exposing entities](#preparation)

## Installation

### HACS (recommended)

[![Open your Home Assistant instance and open a repository inside the Home Assistant Community Store.](https://my.home-assistant.io/badges/hacs_repository.svg)](https://my.home-assistant.io/redirect/hacs_repository/?owner=shopsD&repository=extended_openai_conversation&category=integration)

1. Click the button above, or in Home Assistant go to HACS > Integrations > ⋮
   (top right) > Custom repositories and add repository URL
   `https://github.com/shopsD/extended_openai_conversation`, category
   `Integration`
2. Find "Extended OpenAI Conversation" in HACS and install it

### Manual

1. Copy the `extended_openai_conversation` folder from `custom_components/` into
   `<config directory>/custom_components`
2. Restart Home Assistant
3. Go to Settings > Devices & Services.
4. In the bottom right corner, select the Add Integration button.
5. Follow the instructions on screen to complete the setup (API Key is
   required).
   - [Generating an API Key](https://www.home-assistant.io/integrations/openai_conversation/#generate-an-api-key)
   - Specify "Base Url" if using OpenAI compatible servers like Azure OpenAI
     (also with APIM), LocalAI, otherwise leave as it is.
6. Go to Settings >
   [Voice Assistants](https://my.home-assistant.io/redirect/voice_assistants/).
7. Click to edit Assistant (named "Home Assistant" by default).
8. Select "Extended OpenAI Conversation" from "Conversation agent" tab.
   <details>

   <summary>guide image</summary>
   <img width="500" alt="스크린샷 2023-10-07 오후 6 15 29" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/0849d241-0b82-47f6-9956-fdb82d678aca">

   </details>

## Existing installations

This fork uses the same `extended_openai_conversation` integration domain as
the original integration and Extended OpenAI Conversation 2. Only one version
can be installed under that domain at a time. Back up Home Assistant before
switching repositories, and verify the configuration after restarting.

## Preparation

After installed, you need to expose entities from
"http://{your-home-assistant}/config/voice-assistants/expose".

## Examples

### 1. Turn on single entity

https://github.com/jekalmin/extended_openai_conversation/assets/2917984/938dee95-8907-44fd-9fb8-dc8cd559fea2

### 2. Turn on multiple entities

https://github.com/jekalmin/extended_openai_conversation/assets/2917984/528f5965-94a7-4cbe-908a-e24f7bbb0a93

### 3. Hook with custom notify function

https://github.com/jekalmin/extended_openai_conversation/assets/2917984/4a575ee7-0188-41eb-b2db-6eab61499a99

### 4. Add automation

https://github.com/jekalmin/extended_openai_conversation/assets/2917984/04b93aa6-085e-450a-a554-34c1ed1fbb36

### 5. Play Netflix

https://github.com/jekalmin/extended_openai_conversation/assets/2917984/64ba656e-3ae7-4003-9956-da71efaf06dc

## Configuration

### Options

By clicking a button from Edit Assist, Options can be customized.<br/> Options
include
[OpenAI Conversation](https://www.home-assistant.io/integrations/openai_conversation/)
options and two new options.

- `Attach Username`: Pass the active user's name (if applicable) to OpenAI via
  the message payload. Currently, this only applies to conversations through the
  UI or REST API.

- `Maximum Function Calls Per Conversation`: limit the number of function calls
  in a single conversation. (Sometimes function is called over and over again,
  possibly running into infinite loop)
- `Extra body`: a Jinja-templatable JSON string merged into the chat
  completions request body — passthrough for OpenAI-compatible backends
  (Ollama, llama.cpp, vLLM, LM Studio) that accept provider-specific fields
  outside the standard schema. Only shown on the Advanced options step. Empty
  disables it. Example: `{"chat_template_kwargs": {"enable_thinking": false}}`
  to disable Qwen3's reasoning/"thinking" mode per-request.
- `Functions`: A list of mappings of function spec to function.
  - `spec`: Function which would be passed to
    [functions](https://platform.openai.com/docs/api-reference/chat/create#chat-create-functions)
    of [chat API](https://platform.openai.com/docs/api-reference/chat/create).
  - `function`: function that will be called.

| Edit Assist                                                                                                                                  | Options                                                                                                                                                                              |
| -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| <img width="608" alt="1" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/bb394cd4-5790-4ac9-9311-dbcab0fcca56"> | <img width="591" alt="스크린샷 2023-10-10 오후 10 53 57" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/431e4bc5-87a0-4d7b-8da0-6273f955877f"> |

### MCP Options
- `Server ID`: This is a unique ID that the agent uses when identifying which server a tool belongs to. Changing this value after assigning permanent tools can cause an agent to attempt to call the tool with incorrect data and will likely cause the call to fail or call an incorrect server
- `Description`: This is an optional description that is used to give the agent an overview of the server and its purpose
- `HTTP headers`: Custom headers sent to the MCP server with every request. This can be a key pair with each key and pair as a new YAML object. E.g `Authorization: "Bearer <your bearer token>"`
- `Server uses OAuth`: This is used to enable OAuth based authentication on the server
- `Perform initial tool discovery`: The integration will attempt to connect to the MCP server during configuration and gather a list of exposed tools. This can be used to provide a list of tools that are disabled so the agent cannot call (or even see) the tool. It can also be used to provide a list of tools that are always visible to the agent on each prompt without the agent needing to do a lookup/search.
- `Enable on-demand discovery`: This allows the agent to perform a search for additional tools that were not permanently assigned.
- `Permanent tool selection behaviour`: This is used to tell the integration to either include (Selected) or Exclude (Unselected) the tools added in the `Permanent tool selection`. Permanent tools are always sent to the agent with every prompt so the agent can see them without having to do a lookup/search.
- `Include permanent tool schemas`: This allows any permanent tools to also include their schema with each prompt. This will consume more tokens and the agent can always lookup the schema if this is unchecked
- `Disabled tool selection behaviour`: This is used to prevent the agent from seeing any of the tools shown (Selected) or to only see the tools shown (Unselected) when it performs a lookup/search
- `Tool name regular expression`: This is a filter to exclude any tools that match this filter when an agent does a tool search/lookup. This only searches the name of the tool and does not search descriptions. This filter uses Regular expressions (regex). Any tools that match this search will not be available or seen by an agent. E.g
```
.*delete.*
```
will disable any tools that contain the word `delete` (case sensitive) in the name
- `Regular expression timeout`: When the integration attempts a search with regular expressions (including if an agent is also performing a search and is using regular expressions to search for a tool/server), this timeout is used to prevent the integration from getting stuck. This can be a decimal number

Conversation agents provide `Automatically add permanent MCP tools`
and `Automatically add default MCP prompt` options. Each adds its content as a
separate system message. The main prompt template can independently place MCP
context using these Jinja variables:

- `{{ permanent_mcp_tools }}`: The permanent catalogues for all assigned and
  loaded MCP servers, or an empty string when none are available.
- `{{ default_mcp_prompt }}`: The default MCP dispatcher instructions, or an
  empty string when no assigned MCP server is loaded.

Enabling automatic addition while also using the corresponding template variable
will result in the agent receiving that content more than once in a request.

AI Task agents provide separate `Permanent MCP tools placement` and `Default MCP
prompt placement` selectors instead of an editable prompt. For each type of
content, `Dedicated system prompt` adds an additional system message, `Merged
system prompt` prepends it to the existing system message for models that only
support one system message, `User input` prepends it to the existing user
message, and `Disabled` omits its automatic insertion.

**NOTES:**
- `mcp` is a reserved function name and cannot be used by any other custom functions with this integration
- If `On-Demand Discovery` is disabled and no permanent tools are provided, then the Agent will not be able to call any MCP tool.
- Setting permanent and specific disabled tools is only possible if `Perform initial tool discovery` was enabled. Setting specific disabled tools also requires `On-Demand Discovery` to be enabled. Regex based disabling of tools is only available if `On-Demand Discovery` is enabled.
- If a tool is in the disabled tool selection but would be excluded from the regex, the tool will still be unavailable to the agent. The regex search does not override the manually specified disabled tools.
- Permanent tools always bypass the disabled filters and are always available
- If a server ID and tool name are manually given to the agent in a prompt but they are disabled in the config and the agent attempts to call the tool, the integration will deny the request
- If an agent is given a server ID in the prompt but the server has not been assigned to the agent, then the integration will prevent the agent from using any tool on that server
- If the server ID is changed or deleted and is assigned to an agent, the agent will need to have its config updated to the new ID or have the ID removed
- A tool cannot be both in the `Permanent tool selection` and the `Disabled tool selection` for a single server
- The permanent context size in the review section is an estimation of how many additional tokens are consumed by any agent using the current MCP server with its present configuration. The size can be reduced by enabling `On-Demand discovery` and reducing the number of `Permanent tools`. You may also turn off `Include permanent tool schemas`. However these actions will lead to more tool calls
- If the config reports a connection has failed, the MCP server can still be saved, but calls to that MCP server may fail
- Both Conversation Agents and Task Agents can have access to MCP servers but they must be assigned an MCP server to be able to use it
- You can also manually specify a tool to manually expose to a conversation Agent in the prompt settings by telling it the server ID and tool name however, this method will not bypass any disabled tool filtering
- The integration will always check for MCP server connectivity during configuration even if `Perform initial tool discovery` is disabled.
- **SECURITY:** Only connect to MCP servers you trust and ensure their instructions do not contain malicious prompt injections

### Compaction
The integration will perform compaction based on the specified compaction strategies and targeted token limits
- Rolling Summary: When the context limit is reached, the integration will send the entire conversation to your AI Endpoint to summarise the entire conversation then will replace the old messages with the summary. It will attempt to preserve up to the specified number of messages verbatim, however if this still exceeds the target token limit, it will keep summarising until the limit is reduced and delete the old messages. This is a lossy compaction
- Semantic embedding recall: If an embeddings endpoint has been added, then the old messages will be stored in a local embeddings database verbatim. When any message is sent, the integration will perform an embeddings lookup for old messages related to the current message and supply that to the agent alongside the current message for additional context. The agent can also use built in functions to search the current conversation history for related messages. The old messages are still deleted from the conversation but are stored locally and supplied to the agent based on similarity
- Literal text recall: While similar to embeddings, this does a literal text based lookup of old messages in the conversation. This does not happen automatically and requires the agent to specifically lookup the old message for matching text
- Oversized tool result pagination: This is not strictly a compaction method but relates to compaction behaviour. When an agent calls a tool with results that are beyond the specified limit of tokens, the integration will paginate the tool results allowing agents to browse the results of the tool without exceeding their context size. If there is not enough room in the available context for the tool result metadata that can still cause a turn failure.

**NOTES**
- Because embeddings uses semantic similarity, a reranking model can also be provided to increase the likely hood of matches. A tolerance before the integration drops similarities can also be specified. These messages are available for the agent to search on each message turn including recollection snapshots that the agent can cycle through. This is designed in such a way that each recall operates in a fixed "page" size to prevent the recollection exceeding the context limit again.
- The message searches do not operate across conversations and are local only to the present conversation.
- While the messages are stored in the local Home Assistant instance, a configurable expirey time is provided at which point the old messages and embeddings data is completely deleted permanently. They can also be deleted manually by enabling the clear toggles in the advanced tabs
- When enabling multiple forms of compaction, the system will perform a fallback, starting with embeddings, then falling back to rolling summary before falling back to deletion if the others fail.
- It is recommended to use at least `literal text` especially for long conversations as this allows the agents to recall older messages verbatim, that may have been dropped from the current context
- Intra turn compaction allows the integration to compact results returned from an agents tool operations during a single turn, which can occur during deeper/more complex operations
-`browse_recalled_context`, `context_recall`, `context_search` and `browse_tool_result` are reserved function names for this integration and relate to compaction. They cannot be used for custom functions. The availability/visibility of these tools to the agent depends on which compaction strategy is enabled for that agent
- `browse_tool_result` works independently of rolling summary, embedding recall, and literal recall. Disabling it restores full result delivery, including the possibility of context overflow for oversized results.

### Agent activity and cancellation

Each conversation and AI Task agent has an activity sensor. Its `active_conversations` attribute lists current turns by conversation ID, including the current activity, function name, and reasoning when the provider supplies it. Its `turn_history` attribute contains recent completed, cancelled, or failed turns. These attributes are kept in memory and excluded from Recorder. The advanced agent setting **Activity history turns** controls how many completed turns are retained. Set it to zero to disable turn history.

To cancel a particular active turn, call the `extended_openai_conversation.cancel_turn` action with its agent entity ID and conversation ID:

```yaml
action: extended_openai_conversation.cancel_turn
data:
  agent_id: conversation.my_agent
  conversation_id: "conversation-id"
```

The action does not cancel a turn while it is compacting. Cancelling cannot undo actions already sent to Home Assistant or external services. Reasoning and tool names are visible to clients that can read the sensor.

### Functions

#### Supported function types

- `native`: built-in function provided by "extended_openai_conversation".
  - Currently supported native functions and parameters are:
    - `execute_service`
      - `domain`(string): domain to be passed to `hass.services.async_call`
      - `service`(string): service to be passed to `hass.services.async_call`
      - `service_data`(object): service_data to be passed to
        `hass.services.async_call`.
        - `entity_id`(string): target entity
        - `device_id`(string): target device
        - `area_id`(string): target area
    - `add_automation`
      - `automation_config`(string): An automation configuration in a yaml
        format
    - `get_history`
      - `entity_ids`(list): a list of entity ids to filter
      - `start_time`(string): defaults to 1 day before the time of the request.
        It determines the beginning of the period
      - `end_time`(string): the end of the period in URL encoded format
        (defaults to 1 day)
      - `minimal_response`(boolean): only return last_changed and state for
        states other than the first and last state (defaults to true)
      - `no_attributes`(boolean): skip returning attributes from the database
        (defaults to true)
      - `significant_changes_only`(boolean): only return significant state
        changes (defaults to true)
- `script`: A list of services that will be called
- `template`: The value to be returned from function.
- `rest`: Getting data from REST API endpoint.
- `scrape`: Scraping information from website
- `composite`: A sequence of functions to execute.

Below is a default configuration of functions.

```yaml
- spec:
    name: execute_services
    description:
      Use this function to execute service of devices in Home Assistant.
    parameters:
      type: object
      properties:
        list:
          type: array
          items:
            type: object
            properties:
              domain:
                type: string
                description: The domain of the service
              service:
                type: string
                description: The service to be called
              service_data:
                type: object
                description:
                  The service data object to indicate what to control.
                properties:
                  entity_id:
                    type: string
                    description:
                      The entity_id retrieved from available devices. It must
                      start with domain, followed by dot character.
                required:
                  - entity_id
            required:
              - domain
              - service
              - service_data
  function:
    type: native
    name: execute_service
    entity_filter:
      mode: deny
      entities: []
      deny_pattern: ""
      regex_timeout: 0.1
```

`entity_filter` is optional internal configuration for `execute_service`,
`execute_service_single` and the default `get_attributes` template. The global
`mode` defaults to `deny`: unlisted entities are allowed and listed entities
are denied. Global `allow` mode denies unlisted entities and allows listed
entities. Each entity can override the global mode and supply Home Assistant
conditions:

```yaml
entity_filter:
  mode: deny
  entities:
    - switch.always_blocked
    - lock.front_door:
        conditions:
          - condition: state
            entity_id: input_boolean.block_agent_unlocking
            state: "on"
    - switch.heater:
        mode: allow
        conditions:
          - condition: template
            value_template: >-
              {{ is_state('binary_sensor.someone_home', 'on') }}
    - switch.garage_door:
        mode: deny
        conditions:
          - condition: not
            conditions:
            - condition: state
              entity_id: input_boolean.alarm_is_active
              state: "off"
```

Plain entries inherit the global mode. For a mapped entity, `deny` denies
access when its conditions are true and allows access when they are false while `allow` allows access only when its conditions are true. Entities without a condition always have the current mode applied. Multiple conditions must all pass, and HA's nested `and`, `or`,
`not`, state and template conditions are supported. Templates can reference
`entity_id`, which is the entity being checked. Conditions are evaluated against live
state on each access, including both scheduling and execution of delayed service
calls. Malformed rules and repeated entity IDs in the `entities` list are rejected
during configuration.
Condition setup/evaluation errors reported by Home Assistant deny access and are also logged.

`deny_pattern` is always an independent hard deny matched against the complete
entity ID. It does not follow or invert with `mode`. Use a regular expression to specify what entities to match. Entities can still be manually specified in the main prompt

`blocking` is optional configuration for `execute_service` and
`execute_service_single`. When `true`, each
service call waits for the service to finish before the next one starts.
Defaults to `false`, which only dispatches the call. Home Assistant applies no
timeout to blocking calls, so a long-running service, such as a long script,
delays the reply.

#### Specification (Spec)

Specification is a
[function schema](https://platform.openai.com/docs/guides/function-calling#defining-functions)
defined by openai which will be passed to LLM as a tool.

Reserved Parameters:

- `delay`: If specified, function will be executed in background after a delay.
  See
  [example](https://github.com/shopsD/extended_openai_conversation/tree/develop/examples/function/timer).
  - ```yaml
    delay:
      type: object
      description: Time to wait before execution
      properties:
        hours:
          type: integer
          minimum: 0
        minutes:
          type: integer
          minimum: 0
        seconds:
          type: integer
          minimum: 0
    ```
- `final_response`: Optional reply written by the model in the same call, used
  to skip the follow-up request. See [Final response](#final-response).

#### Final response

Normally, after performing an action, the assistant makes another request to
the AI model to generate its reply.

The optional `final_response` parameter allows the assistant to prepare its
reply alongside the requested action. If the action succeeds, the prepared
reply is used immediately, reducing response times and token usage.

**Configuration**

To enable this feature, add the following property under
`spec.parameters.properties` to your function's specification:

```yaml
final_response:
  type: string
  description: >-
    Short reply for the user. Only set it if this call fully completes the
    request. Omit it if you still need to call other functions, look something
    up or check the result.
```

The assistant decides on each call whether to include the reply. Leaving it out
keeps the normal behaviour. This decision is made before the action runs, so
keep the description above, or similar wording, to avoid replies that end the
request too early.

This feature is disabled by default. Only enable it for functions whose result
the assistant does not need to read, because the reply is written before the
action runs.

**Supported functions**

- Native service execution (`execute_service` and `execute_service_single`):
  all requested service calls must succeed.
- Scripts: the script must explicitly report successful execution by setting
  `_function_result` to `{success: true}`. Set it as the last step of the
  script.

If execution fails, the assistant will process the result and respond as
normal.

**Limitations**

- Not supported for delayed actions or AI Tasks using structured output.
- When several functions are called together, all must support this feature
  and report success.
- Not used while answering a message if the assistant has searched or browsed
  archived context, if automatic retrieval has more pages available, or if a
  function result was too large and had to be paginated.
- By default, Home Assistant does not wait for service calls to finish. To
  enable this behaviour, set `blocking: true` in the native function
  configuration.

### Skills

Skills are reusable AI capabilities that can be enabled per conversation. Each
skill provides specialized knowledge and instructions to the AI agent.

Skills are loaded from `<config directory>/extended_openai_conversation/skills/`
directory. You can download skills from the repository or create your own.

#### Using Skills

1. Download a skill using the service:

   ```yaml
   service: extended_openai_conversation.download_skill
   data:
     skill_name: crypto
   ```

2. Enable skills through Options:
   - Go to Settings > Voice Assistants > Edit Assistant > Options
   - Select skills to enable from the list

For detailed information about creating and managing skills, see
[Skills Documentation](https://github.com/shopsD/extended_openai_conversation/tree/develop/examples/skills).

## Function Usage

This is an example of configuration of functions.

Copy and paste below yaml configuration into "Functions".<br/> Then you will be
able to let OpenAI call your function.

### 1. template

#### 1-1. Get current weather

For real world example, see
[weather](https://github.com/shopsD/extended_openai_conversation/tree/develop/examples/function/weather).<br/>
This is just an example from
[OpenAI documentation](https://platform.openai.com/docs/guides/function-calling/common-use-cases)

```yaml
- spec:
    name: get_current_weather
    description: Get the current weather in a given location
    parameters:
      type: object
      properties:
        location:
          type: string
          description: The city and state, e.g. San Francisco, CA
        unit:
          type: string
          enum:
            - celcius
            - farenheit
      required:
        - location
  function:
    type: template
    value_template: The temperature in {{ location }} is 25 {{unit}}
```

<img width="300" alt="스크린샷 2023-10-07 오후 7 56 27" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/05e31ea5-daab-4759-b57d-9f5be546bac8">

### 2. script

#### 2-1. Add item to shopping cart

```yaml
- spec:
    name: add_item_to_shopping_cart
    description: Add item to shopping cart
    parameters:
      type: object
      properties:
        item:
          type: string
          description: The item to be added to cart
      required:
        - item
  function:
    type: script
    sequence:
      - service: shopping_list.add_item
        data:
          name: "{{item}}"
```

<img width="300" alt="스크린샷 2023-10-07 오후 7 54 56" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/89060728-4703-4e57-8423-354cdc47f0ee">

#### 2-2. Send messages to another messenger

In order to accomplish "send it to Line" like
[example3](#3-hook-with-custom-notify-function), register a notify function like
below.

```yaml
- spec:
    name: send_message_to_line
    description: Use this function to send message to Line.
    parameters:
      type: object
      properties:
        message:
          type: string
          description: message you want to send
      required:
        - message
  function:
    type: script
    sequence:
      - service: script.notify_all
        data:
          message: "{{ message }}"
```

<img width="300" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/16dc4ca0-c823-4dfe-a2b7-1ba7623acc70">

#### 2-3. Get events from calendar

In order to pass result of calling service to OpenAI, set response variable to
`_function_result`.

```yaml
- spec:
    name: get_events
    description: Use this function to get list of calendar events.
    parameters:
      type: object
      properties:
        start_date_time:
          type: string
          description: The start date time in '%Y-%m-%dT%H:%M:%S%z' format
        end_date_time:
          type: string
          description: The end date time in '%Y-%m-%dT%H:%M:%S%z' format
      required:
        - start_date_time
        - end_date_time
  function:
    type: script
    sequence:
      - service: calendar.get_events
        data:
          start_date_time: "{{start_date_time}}"
          end_date_time: "{{end_date_time}}"
        target:
          entity_id:
            - calendar.[YourCalendarHere]
            - calendar.[MoreCalendarsArePossible]
        response_variable: _function_result
```

<img width="300" alt="스크린샷 2023-10-31 오후 9 04 56" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/7a6c6925-a53e-4363-a93c-45f63951d41b">

#### 2-4. Play Youtube on TV

```yaml
- spec:
    name: play_youtube
    description: Use this function to play Youtube.
    parameters:
      type: object
      properties:
        video_id:
          type: string
          description: The video id.
      required:
        - video_id
  function:
    type: script
    sequence:
      - service: webostv.command
        data:
          entity_id: media_player.{YOUR_WEBOSTV}
          command: system.launcher/launch
          payload:
            id: youtube.leanback.v4
            contentId: "{{video_id}}"
      - delay:
          hours: 0
          minutes: 0
          seconds: 10
          milliseconds: 0
      - service: webostv.button
        data:
          entity_id: media_player.{YOUR_WEBOSTV}
          button: ENTER
```

<img width="300" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/d5c9e0db-8d7c-4a7a-bc46-b043627ffec6">

#### 2-5. Play Netflix on TV

```yaml
- spec:
    name: play_netflix
    description: Use this function to play Netflix.
    parameters:
      type: object
      properties:
        video_id:
          type: string
          description: The video id.
      required:
        - video_id
  function:
    type: script
    sequence:
      - service: webostv.command
        data:
          entity_id: media_player.{YOUR_WEBOSTV}
          command: system.launcher/launch
          payload:
            id: netflix
            contentId: "m=https://www.netflix.com/watch/{{video_id}}"
```

<img width="300" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/346065d3-7ab9-49c8-ba30-b79b37a5f084">

### 3. native

#### 3-1. Add automation

Before adding automation, I highly recommend set notification on
`automation_registered_via_extended_openai_conversation` event and create
separate "Extended OpenAI Assistant" and "Assistant"

(Automation can be added even if conversation fails because of failure to get
response message, not automation)

| Create Assistant                                                                                                                             | Notify on created                                                                                                                                                                    |
| -------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| <img width="830" alt="1" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/b7030a46-9a4e-4ea8-a4ed-03d2eb3af0a9"> | <img width="1116" alt="스크린샷 2023-10-13 오후 6 01 40" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/7afa3709-1c1d-41d0-8847-70f2102d824f"> |

Copy and paste below configuration into "Functions"

**For English**

```yaml
- spec:
    name: add_automation
    description: Use this function to add an automation in Home Assistant.
    parameters:
      type: object
      properties:
        automation_config:
          type: string
          description:
            A configuration for automation in a valid yaml format. Next line
            character should be \n. Use devices from the list.
      required:
        - automation_config
  function:
    type: native
    name: add_automation
```

**For Korean**

```yaml
- spec:
    name: add_automation
    description: Use this function to add an automation in Home Assistant.
    parameters:
      type: object
      properties:
        automation_config:
          type: string
          description:
            A configuration for automation in a valid yaml format. Next line
            character should be \\n, not \n. Use devices from the list.
      required:
        - automation_config
  function:
    type: native
    name: add_automation
```

<img width="300" alt="스크린샷 2023-10-31 오후 9 32 27" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/55f5fe7e-b1fd-43c9-bce6-ac92e203598f">

#### 3-2. Get History

Get state history of entities

```yaml
- spec:
    name: get_history
    description: Retrieve historical data of specified entities.
    parameters:
      type: object
      properties:
        entity_ids:
          type: array
          items:
            type: string
            description: The entity id to filter.
        start_time:
          type: string
          description: Start of the history period in "%Y-%m-%dT%H:%M:%S%z".
        end_time:
          type: string
          description: End of the history period in "%Y-%m-%dT%H:%M:%S%z".
      required:
        - entity_ids
  function:
    type: composite
    sequence:
      - type: native
        name: get_history
        response_variable: history_result
      - type: template
        value_template: >-
          {% set ns = namespace(result = [], list = []) %} {% for item_list in
          history_result %}
              {% set ns.list = [] %}
              {% for item in item_list %}
                  {% set last_changed = item.last_changed | as_timestamp |
          timestamp_local if item.last_changed else None %}
                  {% set new_item = dict(item, last_changed=last_changed) %}
                  {% set ns.list = ns.list + [new_item] %}
              {% endfor %}
              {% set ns.result = ns.result + [ns.list] %}
          {% endfor %} {{ ns.result }}
```

<img width="300" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/32217f3d-10fc-4001-9028-717b1683573b">

### 4. scrape

#### 4-1. Get current HA version

Scrape version from webpage, "https://www.home-assistant.io"

Unlike [scrape](https://www.home-assistant.io/integrations/scrape/),
"value_template" is added at root level in which scraped data from sensors are
passed.

```yaml
- spec:
    name: get_ha_version
    description: Use this function to get Home Assistant version
    parameters:
      type: object
      properties:
        dummy:
          type: string
          description: Nothing
  function:
    type: scrape
    resource: https://www.home-assistant.io
    value_template: "version: {{version}}, release_date: {{release_date}}"
    sensor:
      - name: version
        select: ".current-version h1"
        value_template: '{{ value.split(":")[1] }}'
      - name: release_date
        select: ".release-date"
        value_template: "{{ value.lower() }}"
```

<img width="300" alt="스크린샷 2023-10-31 오후 9 46 07" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/e640c3f3-8d68-486b-818e-bd81bf71c2f7">

### 5. rest

#### 5-1. Get friend names

- Sample URL: https://jsonplaceholder.typicode.com/users

```yaml
- spec:
    name: get_friend_names
    description: Use this function to get friend_names
    parameters:
      type: object
      properties:
        dummy:
          type: string
          description: Nothing.
  function:
    type: rest
    resource: https://jsonplaceholder.typicode.com/users
    value_template: '{{value_json | map(attribute="name") | list }}'
```

<img width="300" alt="스크린샷 2023-10-31 오후 9 48 36" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/f968e328-5163-4c41-a479-76a5406522c1">

### 6. composite

#### 6-1. Search Youtube Music

When using
[ytube_music_player](https://github.com/KoljaWindeler/ytube_music_player), after
`ytube_music_player.search` service is called, result is stored in attribute of
`sensor.ytube_music_player_extra` entity.<br/>

```yaml
- spec:
    name: search_music
    description: Use this function to search music
    parameters:
      type: object
      properties:
        query:
          type: string
          description: The query
      required:
        - query
  function:
    type: composite
    sequence:
      - type: script
        sequence:
          - service: ytube_music_player.search
            data:
              entity_id: media_player.ytube_music_player
              query: "{{ query }}"
      - type: template
        value_template: >-
          media_content_type,media_content_id,title {% for media in
          state_attr('sensor.ytube_music_player_extra', 'search') -%}
            {{media.type}},{{media.id}},{{media.title}}
          {% endfor%}
```

<img width="300" alt="스크린샷 2023-11-02 오후 8 40 36" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/648efef8-40d1-45d2-b3f9-9bac4a36c517">

### 7. sqlite

#### 7-1. Let model generate a query

- Without examples, a query tries to fetch data only from "states" table like
  below
  > Question: When did bedroom light turn on? <br/> Query(generated by gpt):
  > SELECT \* FROM states WHERE entity_id = 'input_boolean.livingroom_light_2'
  > AND state = 'on' ORDER BY last_changed DESC LIMIT 1
- Since "entity_id" is stored in "states_meta" table, we need to give examples
  of question and query.
- Not secured, but flexible way

```yaml
- spec:
    name: query_histories_from_db
    description: >-
      Use this function to query histories from Home Assistant SQLite database.
      Example:
        Question: When did bedroom light turn on?
        Answer: SELECT datetime(s.last_updated_ts, 'unixepoch', 'localtime')
      last_updated_ts FROM states s INNER JOIN states_meta sm ON s.metadata_id =
      sm.metadata_id INNER JOIN states old ON s.old_state_id = old.state_id
      WHERE sm.entity_id = 'light.bedroom' AND s.state = 'on' AND s.state !=
      old.state ORDER BY s.last_updated_ts DESC LIMIT 1
        Question: Was livingroom light on at 9 am?
        Answer: SELECT datetime(s.last_updated_ts, 'unixepoch', 'localtime')
      last_updated, s.state FROM states s INNER JOIN states_meta sm ON
      s.metadata_id = sm.metadata_id INNER JOIN states old ON s.old_state_id =
      old.state_id WHERE sm.entity_id = 'switch.livingroom' AND s.state !=
      old.state AND datetime(s.last_updated_ts, 'unixepoch', 'localtime') <
      '2023-11-17 08:00:00' ORDER BY s.last_updated_ts DESC LIMIT 1
    parameters:
      type: object
      properties:
        query:
          type: string
          description: A fully formed SQL query.
  function:
    type: sqlite
```

| Get last changed date time of state                                                                                                                                                 | Get state at specific time                                                                                                                                                          |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <img width="300" alt="스크린샷 2023-11-19 오후 5 32 56" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/5a25db59-f66c-4dfd-9e7b-ae6982ed3cd2"> | <img width="300" alt="스크린샷 2023-11-19 오후 5 32 30" src="https://github.com/jekalmin/extended_openai_conversation/assets/2917984/51faaa26-3294-4f96-b115-c71b268b708e"> |

**FAQ**

1. Can gpt modify or delete data?
   > No, since connection is created in a read only mode, data are only used for
   > fetching.
2. Can gpt query data that are not exposed in database?
   > Yes, it is hard to validate whether a query is only using exposed entities.
3. Query uses UTC time. Is there any way to adjust timezone?
   > Yes. Set "TZ" environment variable to your
   > [region](https://en.wikipedia.org/wiki/List_of_tz_database_time_zones) (eg.
   > `Asia/Seoul`). <br/> Or use plus/minus hours to adjust instead of
   > 'localtime' (eg. `datetime(s.last_updated_ts, 'unixepoch', '+9 hours')`).

#### 7-2. Let model generate a query (with minimum validation)

- If need to check at least "entity_id" of exposed entities is present in a
  query, use "is_exposed_entity_in_query" in combination with "raise".
- Not secured enough, but flexible way

```yaml
- spec:
    name: query_histories_from_db
    description: >-
      Use this function to query histories from Home Assistant SQLite database.
      Example:
        Question: When did bedroom light turn on?
        Answer: SELECT datetime(s.last_updated_ts, 'unixepoch', 'localtime')
      last_updated_ts FROM states s INNER JOIN states_meta sm ON s.metadata_id =
      sm.metadata_id INNER JOIN states old ON s.old_state_id = old.state_id
      WHERE sm.entity_id = 'light.bedroom' AND s.state = 'on' AND s.state !=
      old.state ORDER BY s.last_updated_ts DESC LIMIT 1
        Question: Was livingroom light on at 9 am?
        Answer: SELECT datetime(s.last_updated_ts, 'unixepoch', 'localtime')
      last_updated, s.state FROM states s INNER JOIN states_meta sm ON
      s.metadata_id = sm.metadata_id INNER JOIN states old ON s.old_state_id =
      old.state_id WHERE sm.entity_id = 'switch.livingroom' AND s.state !=
      old.state AND datetime(s.last_updated_ts, 'unixepoch', 'localtime') <
      '2023-11-17 08:00:00' ORDER BY s.last_updated_ts DESC LIMIT 1
    parameters:
      type: object
      properties:
        query:
          type: string
          description: A fully formed SQL query.
  function:
    type: sqlite
    query: >-
      {%- if is_exposed_entity_in_query(query) -%}
        {{ query }}
      {%- else -%}
        {{ raise("entity_id should be exposed.") }}
      {%- endif -%}
```

#### 7-3. Defined SQL manually

- Use a user defined query, which is verified. And model passes a requested
  entity to get data from database.
- Secured, but less flexible way

```yaml
- spec:
    name: get_last_updated_time_of_entity
    description: >
      Use this function to get last updated time of entity
    parameters:
      type: object
      properties:
        entity_id:
          type: string
          description: The target entity
  function:
    type: sqlite
    query: >-
      {%- if is_exposed(entity_id) -%}
        SELECT datetime(s.last_updated_ts, 'unixepoch', 'localtime') as
      last_updated_ts
        FROM states s
          INNER JOIN states_meta sm ON s.metadata_id = sm.metadata_id
          INNER JOIN states old ON s.old_state_id = old.state_id
        WHERE sm.entity_id = '{{entity_id}}' AND s.state != old.state ORDER BY
      s.last_updated_ts DESC LIMIT 1 {%- else -%}
        {{ raise("entity_id should be exposed.") }}
      {%- endif -%}
```

### 8. MCP
The MCP functions are embedded in and automatically provided to the agent when an MCP server is assigned to it and are not user editable. For reference, the agent is able to see 4 actions through its MCP function:
- **List servers**: This is a query in which it can lookup what servers it can access. It can optionally return cached initialization information or query the server for the latest information and report which fields changed. While the agent can compare the latest against the cached, it cannot update the cached data and this requires reconfiguring the MCP server and resaving after it performs the connection check (no config modifications are required as this is automatically updated if the configuration menu reports the connection as successful)
- **List tools**: The agent can search for any tools across any of its assigned MCP servers and is capable of limiting its search to specific sections such as tool name and tool description
- **Get Tool Details**: The agent can retrieve a tool's input and output schemas plus any title, description, MCP annotations, and task-support status supplied by the server. Details the server does not provide are omitted. It can only get details of tools that it has been permitted to use within its assigned MCP servers.
- **Execute Tool**: The agent uses this to make a call to the MCP server. The tool supports most image common formats and wav and mp3. If a format is unsupported, the agent is told it is unsupported.

**NOTE: If the MCP Server has `On-Demand Discovery` disabled in the config, then `List tools` will always give the agent an empty list of tools. If the agent tries to use a tool that it is not permitted to use, such as if it remembers the tool name and server but then it was disabled, the agent will be told the tool cannot be found**

## Practical Usage

See more practical
[examples](https://github.com/shopsD/extended_openai_conversation/tree/develop/examples).

For comprehensive documentation, visit
[https://extended-openai-conversation.mintlify.app](https://extended-openai-conversation.mintlify.app).

## Logging

In order to monitor logs of API requests and responses, add following config to
`configuration.yaml` file

```yaml
logger:
  logs:
    custom_components.extended_openai_conversation: info
```
