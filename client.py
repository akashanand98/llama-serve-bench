import json

import httpx


def main():
    payload = {
        "messages": [
            {
                "role": "system",
                "content": "Follow the user's instructions precisely.",
            },
            {
                "role": "user",
                "content": "Hi, what's NIC?",
            },
        ],
        "temperature": 0.0,
        "max_tokens": 128,
        "seed": 42,
        "cache_prompt": False,
        "stream": True,
    }

    timeout = httpx.Timeout(
        connect=10.0,
        read=300.0,
        write=30.0,
        pool=10.0,
    )

    with httpx.Client(timeout=timeout, trust_env=False) as client:
        with client.stream(
            "POST",
            "http://127.0.0.1:8000/chat",
            json=payload,
        ) as response:
            if response.is_error:
                response.read()
                raise RuntimeError(
                    f"HTTP {response.status_code}: {response.text}"
                )

            print("Assistant: ", end="", flush=True)

            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue

                data = line[len("data:"):].strip()

                if not data:
                    continue

                if data == "[DONE]":
                    break

                event = json.loads(data)

                if "error" in event:
                    raise RuntimeError(event["error"])

                choices = event.get("choices", [])
                if not choices:
                    continue

                delta = choices[0].get("delta", {})
                text = delta.get("content")

                if text:
                    print(text, end="", flush=True)

            print()


if __name__ == "__main__":
    main()