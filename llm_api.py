import httpx
from logger import log_error
from openai import OpenAI


def _get_reasoning_output(message):
    """相容不同 LLM 回傳格式的推理欄位名稱。"""
    for key in ("reasoning_content", "reasoning"):
        value = None
        if isinstance(message, dict):
            value = message.get(key)
        else:
            try:
                value = getattr(message, key, None)
            except Exception:
                value = None
        if value:
            return value

    model_extra = None
    if isinstance(message, dict):
        model_extra = message.get("model_extra")
    else:
        model_extra = getattr(message, "model_extra", None)

    if isinstance(model_extra, dict):
        for key in ("reasoning_content", "reasoning"):
            value = model_extra.get(key)
            if value:
                return value

    model_dump = getattr(message, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump()
        except Exception:
            dumped = None
        if isinstance(dumped, dict):
            for key in ("reasoning_content", "reasoning"):
                value = dumped.get(key)
                if value:
                    return value

    to_dict = getattr(message, "to_dict", None)
    if callable(to_dict):
        try:
            dumped = to_dict()
        except Exception:
            dumped = None
        if isinstance(dumped, dict):
            for key in ("reasoning_content", "reasoning"):
                value = dumped.get(key)
                if value:
                    return value

    return None

def call_llm_api(config, question_text, prompt_lang="zh"):
    """呼叫 LLM API 進行推論"""

    # 根據評估方法決定 messages 內容
    if config["evaluation"]["evaluation_method"] == "box":
        sys_prompt_cfg = config["evaluation"].get("system_prompt", {})
        if isinstance(sys_prompt_cfg, dict):
            sys_prompt = sys_prompt_cfg.get(prompt_lang, sys_prompt_cfg.get("zh", ""))
        else:
            # 向下相容舊版設定，直接當成字串使用
            sys_prompt = sys_prompt_cfg
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": question_text},
        ]
    else:
        messages = [{"role": "user", "content": question_text}]

    payload = {
        "model": config["model"]["name"],
        "temperature": config["model"]["temperature"],
        "top_p": config["model"]["top_p"],
        "max_tokens": config["model"]["max_tokens"],
        "messages": messages,
    }

    if config["model"].get("frequency_penalty") is not None:
        payload["frequency_penalty"] = config["model"]["frequency_penalty"]

    if config["model"].get("presence_penalty") is not None:
        payload["presence_penalty"] = config["model"]["presence_penalty"]

    repetition_penalty = config["model"].get("repetition_penalty")
    extra_body = config["model"].get("extra_body")
    if extra_body is None:
        extra_body = {}
    elif not isinstance(extra_body, dict):
        raise ValueError("model.extra_body 必須是 dict")
    else:
        extra_body = dict(extra_body)

    if repetition_penalty is not None:
        # 部分後端不支援 top-level repetition_penalty，改放到 extra_body 傳遞。
        extra_body.setdefault("repetition_penalty", repetition_penalty)

    if extra_body:
        payload["extra_body"] = extra_body

    if config["llm_api"]["disable_ssl_verify"]:
        httpx_client = httpx.Client(verify=False)
    else:
        httpx_client = httpx.Client()

    client = OpenAI(
        api_key=config["llm_api"]["api_key"],
        base_url=config["llm_api"]["base_url"],
        http_client=httpx_client,
        max_retries=config["llm_api"]["max_retries"],
        timeout=config["llm_api"]["timeout"],
    )

    try:
        response = client.chat.completions.create(**payload)
        message = response.choices[0].message
        reasoning_content = _get_reasoning_output(message)

        if isinstance(message, dict):
            llm_output = message.get("content")
        else:
            llm_output = getattr(message, "content", None)
            if llm_output is None and hasattr(message, "to_dict"):
                try:
                    llm_output = message.to_dict().get("content")
                except Exception:
                    llm_output = None

        return {
            "llm_output": llm_output,
            "reasoning_content": reasoning_content,
        }

    except Exception as e:
        log_error(f"LLM API 錯誤: {e}")
        raise e
