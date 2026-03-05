import os, json, math

from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "<your OpenAI API key if not set as env var>"))


def get_completion(
    messages: str,
    model: str = "gpt-4",
    max_tokens=500,
    temperature=0,
    stop=None,
    seed=123,
    tools=None,
    logprobs=None,  # whether to return log probabilities of the output tokens or not. If true, returns the log probabilities of each output token returned in the content of message..
    top_logprobs=None,
) -> str:
    params = {
        "model": model,
        "messages": [{"role": "user", "content": messages}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stop": stop,
        "seed": seed,
        "logprobs": logprobs,
        "top_logprobs": top_logprobs,
    }
    if tools:
        params["tools"] = tools

    completion = client.chat.completions.create(**params)
    return completion


def compute_avg_logprob_and_ppl(response: dict) -> tuple[float, float]:
    """
    response: OpenAI logprobs API 결과(JSON)를 파싱한 dict
    return: (avg_logprob, perplexity)
    """
    # logprob 값 추출
    tokens = response["choices"][0]["logprobs"]["content"]
    logprobs = [t["logprob"] for t in tokens if "logprob" in t]

    if not logprobs:
        raise ValueError("No logprobs found in response")

    # 평균 logprob
    avg_logprob = sum(logprobs) / len(logprobs)

    # perplexity 계산
    perplexity = math.exp(-avg_logprob)

    return avg_logprob, perplexity


def main(
    top_logprobs: int = 1,
    pjson: bool = False
):
    prompt = ""
    while True:
        prompt = input("input: ")
        if prompt in ["/exit", "/quit"]:
            break
        data = get_completion(
            messages=prompt,
            logprobs=True,
            top_logprobs=top_logprobs
        ).model_dump()
        
        if pjson:
            print(json.dumps(data, indent=2, ensure_ascii=False))

        print(data["choices"][0]["message"]["content"])
        
        avg_lp, ppl = compute_avg_logprob_and_ppl(data)  # data = 위 JSON dict
        print("Average logprob:", avg_lp)
        print("Perplexity:", ppl)
    print(f"Exit code executed: {prompt}")


if __name__ == "__main__":
    from fire import Fire
    Fire(main)
