import json, math
from typing import Dict, Tuple, List, Any, Optional

from dotenv import load_dotenv
from google import genai
from google.genai.types import GenerateContentConfig, HttpOptions


load_dotenv()


def call_gemini(messages: str):
    client = genai.Client(http_options=HttpOptions(api_version="v1"))
    response = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=messages,
        config=GenerateContentConfig(
            temperature=0.0,
            candidate_count=1,
            top_p=0.95,
            top_k=20,
            response_logprobs=True,
            # logprobs=1
            # responseLogprobs 이런 파라미터가 있으면 활성화 가능하면 넣기
        ),
    )

    return response

def avg_logprob_and_perplexity(
    resp: Dict[str, Any],
    log_base: str = "e",  # "e" (기본) 또는 "10"
) -> Tuple[float, float]:
    """
    주어진 Gemini 응답(dict)에서 avg logprob과 perplexity를 반환합니다.

    - resp: 질문에 주신 형태의 응답 딕셔너리
    - log_base: 로그 밑. 자연로그("e")가 기본. 만약 log_probability가 10밑 로그라면 "10"로 지정.

    return: (avg_logprob, perplexity)
    """
    # 1) 후보 하나 집기 (보통 index=0)
    candidates: List[Dict[str, Any]] = resp.get("candidates") or []
    if not candidates:
        raise ValueError("No candidates in response.")

    cand: Dict[str, Any] = candidates[0]

    # 2) logprobs_result 꺼내기 (snake/camel 모두 대응)
    lpr: Dict[str, Any] = (
        cand.get("logprobs_result")
        or cand.get("logprobsResult")
        or {}
    )

    # 3) chosen_candidates 배열 꺼내기 (snake/camel 모두 대응)
    chosen: List[Dict[str, Any]] = (
        lpr.get("chosen_candidates")
        or lpr.get("chosenCandidates")
        or []
    )
    if not chosen:
        raise ValueError("No chosen_candidates in logprobs result.")

    # 4) 토큰별 log_probability 수집 (snake/camel 모두 대응)
    logps: List[float] = []
    for t in chosen:
        lp = t.get("log_probability")
        if lp is None:
            lp = t.get("logProbability")
        if lp is not None:
            logps.append(float(lp))

    if not logps:
        raise ValueError("No log_probability values found.")

    # 5) 평균 logprob
    avg_lp = sum(logps) / len(logps)

    # 6) perplexity = base^(-avg_logprob)
    if log_base == "10":
        ppl = 10 ** (-avg_lp)
    else:  # 기본: 자연로그
        ppl = math.exp(-avg_lp)

    return avg_lp, ppl


def main(
    pjson: bool = False
):
    prompt = ""
    while True:
        prompt = input("input: ")
        if prompt in ["/exit", "/quit"]:
            break
        data = call_gemini(messages=prompt).to_json_dict()
        print(data["candidates"][0]["content"]["parts"][0]["text"])

        if pjson:
            print(json.dumps(data, indent=2, ensure_ascii=False))

        avg_logprob, perplexity = avg_logprob_and_perplexity(data)
        print(f"Avg Logprob: {avg_logprob}\nPerplexity: {perplexity}")
    print(f"Exit code executed: {prompt}")

if __name__ == "__main__":
    import fire
    fire.Fire(main)