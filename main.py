import argparse
import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types

from call_function import available_functions, call_function
from prompts import system_prompt


def main():

    parser = argparse.ArgumentParser(description="AI Agent")
    parser.add_argument("user_prompt", type=str, help="User prompt")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable not set")
    client = genai.Client(api_key=api_key)

    messages = [
        types.Content(role="user", parts=[types.Part(text=args.user_prompt)]),
    ]
    max_iterations = 20
    got_response = False
    for i in range(max_iterations):
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=messages,
            config=types.GenerateContentConfig(
                tools=[available_functions],
                system_instruction=system_prompt,
                temperature=0,
            ),
        )
        if response.candidates:
            for candidate in response.candidates:
                messages.append(candidate.content)

        if response.usage_metadata is None:
            raise RuntimeError(
                "usage_metadata is none. Gemini API response appears to be malformed"
            )

        if args.verbose:
            print(f"User prompt: {args.user_prompt}\n")
            print(f"Prompt tokens: {response.usage_metadata.prompt_token_count}")
            print(f"Response tokens: {response.usage_metadata.candidates_token_count}")

        print("Response:")

        if response.function_calls is not None:
            function_responses = []
            for function_call in response.function_calls:
                function_call_result = call_function(function_call, args.verbose)
                if not function_call_result.parts:
                    raise Exception("No .parts in result")
                elif function_call_result.parts[0].function_response is None:
                    raise Exception("function_response is None")
                elif function_call_result.parts[0].function_response.response is None:
                    raise Exception("function_response -> response is None")
                function_responses.append(function_call_result.parts[0])
                print(f"Calling function: {function_call.name}({function_call.args})")
                if args.verbose:
                    print(
                        f"-> {function_call_result.parts[0].function_response.response}"
                    )
            messages.append(types.Content(role="user", parts=function_responses))
        else:
            print(response.text)
            got_response = True
            break
    if not got_response:
        sys.exit(1)


if __name__ == "__main__":
    main()
