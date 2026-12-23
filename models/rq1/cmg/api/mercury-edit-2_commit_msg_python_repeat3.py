"""Run Mercury Edit 2 Python commit-message generation three times at one fixed setting."""
import os
import json, random, time
from pathlib import Path
import requests

API_KEY = os.environ["API_KEY"]
API_URL,MODEL=os.environ["API_ENDPOINT"],"mercury-edit-2"
TEMPERATURE,MAX_NEW_TOKENS,EXPERIMENT_RUNS=0.3,64,3
BASE_DIR=Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ["INPUT_DIR"]).resolve()
INPUT_PATH=PROJECT_ROOT / "commitmsg_python_sample.jsonl"
OUTPUT_DIR = Path(os.environ["OUTPUT_DIR"])
INPUT_FIELD,LIMIT,TIMEOUT_SECONDS,MAX_RETRIES="perturbed_code",None,180,6
EXAMPLE_DIFF=("mmm a / tornado / locks . py <nl> ppp b / tornado / locks . py <nl> __all__ = [ ' Condition ' , ' Event ' , ' Semaphore ' ] <nl> - class _ContextManagerFuture ( Future ) : <nl> + class _ReleasingContextManager ( object ) : <nl> - def __init__ ( self , wrapped , exit_callback ) : <nl> + def __init__ ( self , obj ) : <nl> + self . _obj = obj <nl> + def __enter__ ( self ) : pass <nl> + def __exit__ ( self , exc_type , exc_val , exc_tb ) : <nl> + self . _obj . release ( ) <nl> def acquire ( self , timeout = None ) : <nl> - future = gen . _null_future <nl> + future = Future ( ) <nl> + future . set_result ( _ReleasingContextManager ( self ) ) <nl> - return _ContextManagerFuture ( future , self . release ) <nl> + return future <nl>")
EXAMPLE_OUTPUT="Simpler code for Semaphore . acquire ( ) as a context manager ."

def build_prompt(diff):
    prefix=("# TASK\n# You are a programmer who made the TARGET CODE CHANGES below. Write a one-line commit message for the TARGET CODE CHANGES.\n# Do not describe changes from EXAMPLE CODE CHANGES.\n# EXAMPLE CODE CHANGES\n"+EXAMPLE_DIFF+"\n# Commit message: "+EXAMPLE_OUTPUT+"\n# END EXAMPLE\n\n# TARGET CODE CHANGES\n"+diff+"\n# Commit message: ")
    return prefix,"\n# END TARGET"

def complete(session,prompt,suffix):
    payload={"model":MODEL,"prompt":prompt,"suffix":suffix,"temperature":TEMPERATURE,"max_tokens":MAX_NEW_TOKENS,"stream":False}; headers={"Authorization":f"Bearer {API_KEY}","Content-Type":"application/json"}
    for attempt in range(MAX_RETRIES+1):
        try: response=session.post(API_URL,headers=headers,json=payload,timeout=TIMEOUT_SECONDS)
        except requests.RequestException as exc:
            if attempt==MAX_RETRIES: raise RuntimeError(f"Network request failed: {exc}") from exc
            time.sleep(min(60,2**attempt)+random.uniform(0,.5)); continue
        if (response.status_code==429 or response.status_code>=500) and attempt<MAX_RETRIES:
            try: delay=float(response.headers.get("Retry-After") or min(60,2**attempt))
            except ValueError: delay=min(60,2**attempt)
            time.sleep(delay+random.uniform(0,.5)); continue
        if not response.ok: raise RuntimeError(f"API HTTP {response.status_code}: {response.text[:1000]}")
        data=response.json()
        try: text=data["choices"][0]["text"] or ""
        except (KeyError,IndexError,TypeError) as exc: raise RuntimeError(f"Unexpected API response: {json.dumps(data)[:1000]}") from exc
        return text.strip(),data.get("usage",{}),response.headers.get("x-request-id")
    raise AssertionError("unreachable")

def completed_ids(path):
    ids=set()
    if path.exists():
        for line in path.open(encoding="utf-8"):
            try: row=json.loads(line)
            except json.JSONDecodeError: continue
            if row.get("sample_id") and not row.get("api_error"):
                if (row.get("model"), row.get("max_new_tokens"), row.get("temperature")) != (MODEL, MAX_NEW_TOKENS, TEMPERATURE):
                    raise ValueError("Existing output uses another configuration. Choose a new output directory.")
                ids.add(str(row["sample_id"]))
    return ids
def run_once(run_number):
    output_path=OUTPUT_DIR/f"run_{run_number}.jsonl"; completed=completed_ids(output_path); session=requests.Session(); print(f"\n=== run_{run_number}: temperature={TEMPERATURE}, max_new_tokens={MAX_NEW_TOKENS} ===",flush=True)
    with INPUT_PATH.open(encoding="utf-8") as source,output_path.open("a",encoding="utf-8") as output:
        for index,line in enumerate(source):
            if LIMIT is not None and index>=LIMIT: break
            try: row=json.loads(line)
            except json.JSONDecodeError as exc: print(f"Skipping invalid JSON on line {index+1}: {exc}"); continue
            sid=str(row.get("diff_id",f"idx_{index}"))
            if sid in completed: continue
            target=row.get(INPUT_FIELD,"")
            if not target: print(f"Skipping empty input: {sid}"); continue
            print(f"[{index+1}] {sid}",flush=True); started=time.perf_counter(); result=dict(row); result.update(sample_id=sid,experiment_run=run_number)
            try:
                prompt,suffix=build_prompt(target); generated,usage,request_id=complete(session,prompt,suffix); reasoning=usage.get("reasoning_tokens",0) or 0; completion=usage.get("completion_tokens",usage.get("output_tokens",0)) or 0
                result.update(generated_msg=generated,generation_time=time.perf_counter()-started,input_token_count=usage.get("prompt_tokens",usage.get("input_tokens")),reasoning_token_count=reasoning,output_token_count=completion,api_usage=usage,api_request_id=request_id,model=MODEL,temperature=TEMPERATURE,max_new_tokens=MAX_NEW_TOKENS); print(f"    tokens: reasoning={reasoning}, completion={completion}, generated_total={reasoning+completion}",flush=True)
            except Exception as exc: result.update(api_error=str(exc),generation_time=time.perf_counter()-started); print(f"API error for {sid}: {exc}")
            output.write(json.dumps(result,ensure_ascii=False)+"\n"); output.flush()
def main():
    if API_KEY== "" or not API_KEY.strip(): raise SystemExit("Set API_KEY first.")
    if not INPUT_PATH.is_file(): raise SystemExit(f"Input file does not exist: {INPUT_PATH}")
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    for run_number in range(1,EXPERIMENT_RUNS+1): run_once(run_number)
    print("\nAll three experiment runs finished.")
if __name__=="__main__": main()
