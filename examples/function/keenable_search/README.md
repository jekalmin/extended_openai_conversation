## Objective
- Search the web with Keenable

## Prerequisite
Needs a Keenable API key. Google's Custom Search JSON API is discontinued on 1 January 2027; this example is a replacement for `examples/function/google_search`.

The `rest` function can send a POST and custom headers, including an API-key header. See [REST functions](https://github.com/jekalmin/extended_openai_conversation/blob/develop/docs/functions/rest.mdx).

## Function

### search_keenable

```yaml
- spec:
    name: search_keenable
    description: Search the web using the Keenable Search API.
    parameters:
      type: object
      properties:
        query:
          type: string
          description: The search query.
      required:
      - query
  function:
    type: rest
    method: POST
    resource: "https://api.keenable.ai/v1/search"
    headers:
      Content-Type: "application/json"
      X-API-Key: "[KEENABLE_API_KEY]"
    payload_template: '{"query": {{ query | tojson }}, "max_results": 3}'
    value_template: >-
      {% if value_json["results"] %}
      ```csv
      title,url,snippet
      {% for item in value_json["results"] %}
      "{{ item.title | replace(',', ' ') }}","{{ item.url }}","{{ item.snippet | default('') | replace(',', ' ') }}"
      {% endfor %}
      ```
      {% else %}
      No results found,
      {% endif %}
```
