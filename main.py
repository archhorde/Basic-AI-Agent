import argparse
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from call_function import available_functions, call_function
from prompts import system_prompt


def main():
    parser = argparse.ArgumentParser(description="AI Code Assistant")
    parser.add_argument("user_prompt", type=str, help="Prompt to send to Gemini")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable not set")

    client = genai.Client(api_key=api_key)
    messages = [types.Content(role="user", parts=[types.Part(text=args.user_prompt)])]
    verbose = args.verbose
    if verbose:
        print(f"User prompt: {args.user_prompt}\n")

    for _ in range(20):
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=messages,
            config=types.GenerateContentConfig(
                tools=[available_functions], system_instruction=system_prompt
            ),
        )
        if not response.usage_metadata:
            raise RuntimeError("Gemini API response appears to be malformed")

        if verbose:
            print("Prompt tokens:", response.usage_metadata.prompt_token_count)
            print("Response tokens:", response.usage_metadata.candidates_token_count)

        # Add candidates to messages
        for candidate in response.candidates:
            messages.append(candidate.content)

        if response.function_calls:
            function_results = []
            for function_call in response.function_calls:
                function_call_result = call_function(function_call, verbose)
                
                if not function_call_result.parts:
                    raise RuntimeError("Function call result has empty parts list")
                
                function_response = function_call_result.parts[0].function_response
                if function_response is None:
                    raise RuntimeError("Function response is None")
                
                if function_response.response is None:
                    raise RuntimeError("Function response.response is None")
                
                function_results.append(function_call_result.parts[0])

                if verbose:
                    print(f"-> {function_response.response}")

            # Append function results as user message
            messages.append(types.Content(role="user", parts=function_results))
        else:
            print("Response:")
            print(response.text)
            break
    else:
        print("Maximum iterations reached without a final response.")
        exit(1)


if __name__ == "__main__":
    main()
