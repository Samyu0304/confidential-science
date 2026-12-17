"""Provider transport for approved requests. Quick calculations use fixed templates."""

import http.client
import json
import os

TASKS = {
    "pearson": "Pearson correlation coefficient between x and y",
    "spearman": "Pearson correlation coefficient between the average ranks of x and y",
    "regression": "ordinary least squares slope and intercept predicting y from x",
    "change": "mean and sample standard deviation of the paired differences y minus x",
    "summary": "mean, median, sample standard deviation, minimum and maximum of x",
}
FIELDS = {
    "pearson": ["r"],
    "spearman": ["rho"],
    "regression": ["slope", "intercept"],
    "change": ["mean", "sd"],
    "summary": ["mean", "median", "sd", "min", "max"],
}
PROVIDERS = {
    "openai": ("api.openai.com", "/v1/chat/completions", "OPENAI_API_KEY"),
    "anthropic": ("api.anthropic.com", "/v1/messages", "ANTHROPIC_API_KEY"),
}


def specification(method):
    return (
        f"Write a numerical program to calculate {TASKS[method]}. "
        f"Return only a JSON object with keys {', '.join(FIELDS[method])}. "
        'Each value is a prefix expression in JSON. Inputs are "x" and "y", '
        "equal-length finite numeric arrays without missing values. "
        "Allowed functions with one argument: mean, median, sd (sample), min, max, rank "
        "(average rank for ties). Binary functions: cov (sample covariance), "
        "add, sub, mul, div (elementwise with scalar broadcasting). "
        'Example for the difference of two means: {"difference":["sub",["mean","y"],["mean","x"]]}. '
        "Use cov(x,y) divided by the product of standard deviations for correlations. "
        "Express variance as the product of the same sample sd twice. "
        "Use only the stated JSON notation. No numbers, markdown or explanations."
    )


def payload(provider, model, method):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": specification(method)}],
    }
    if provider == "anthropic":
        body["max_tokens"] = 1024
    else:
        body.update(store=False, response_format={"type": "json_object"})
    return body


def complete(provider, body, timeout=45):
    host, path, key = PROVIDERS[provider]
    headers = {"Content-Type": "application/json"}
    if provider == "anthropic":
        headers.update(
            {"x-api-key": os.environ[key], "anthropic-version": "2023-06-01"}
        )
    else:
        headers["Authorization"] = "Bearer " + os.environ[key]
    # Fixed HTTPS destination. Never follow redirects or forward provider errors.
    conn = http.client.HTTPSConnection(host, timeout=timeout)
    try:
        conn.request("POST", path, json.dumps(body), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("Provider rejected request")
        data = json.loads(response.read(512000))
        if provider == "anthropic":
            result = next(b["text"] for b in data["content"] if b["type"] == "text")
        else:
            result = data["choices"][0]["message"]["content"]
        if not isinstance(result, str) or not result.strip():
            raise ValueError("Empty response")
        return result
    finally:
        conn.close()


def generate(provider, model, method):
    code = json.loads(complete(provider, payload(provider, model, method)))
    if not isinstance(code, dict):
        raise ValueError("Expected a program")
    json.dumps(code, allow_nan=False)
    return code
