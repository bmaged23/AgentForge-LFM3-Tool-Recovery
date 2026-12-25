"""Single-turn LFM3 handler factory for BFCL's generation and scoring runner.

The official BFCL package and a loaded model are supplied by the caller. This
handler covers selected single-turn BFCL development categories only.
"""
import time
from .bfcl_adapter import decode_native_calls,tool_schema

SUPPORTED=frozenset({'simple_python','multiple','parallel','parallel_multiple','irrelevance'})


def make_handler(base_handler,tokenizer,model,torch,seed_by_id,settings):
    """Build a BFCL handler without importing BFCL in the project environment."""
    class LFM3Handler(base_handler):
        def inference(self,test_entry,include_input_log,exclude_state_log):
            case_id=test_entry['id'];category=case_id.rsplit('_',1)[0]
            if category not in SUPPORTED or len(test_entry['question'])!=1:
                raise ValueError('unsupported BFCL category or multi-turn case')
            if case_id not in seed_by_id:raise ValueError('case has no pinned seed')
            seed=seed_by_id[case_id]
            if type(seed) is not int or not 0<=seed<2**32:raise ValueError('invalid case seed')
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            tools=[tool_schema(function) for function in test_entry['function']]
            inputs=tokenizer.apply_chat_template(test_entry['question'][0],tools=tools,
                enable_thinking=settings['enable_thinking'],add_generation_prompt=True,
                tokenize=True,return_dict=True,return_tensors='pt').to('cuda:0')
            torch.cuda.synchronize();start=time.monotonic()
            with torch.inference_mode():
                output=model.generate(**inputs,max_new_tokens=settings['max_new_tokens'],
                    do_sample=settings['do_sample'],temperature=settings['temperature'],top_k=settings['top_k'],
                    repetition_penalty=settings['repetition_penalty'],use_cache=settings['use_cache'])
            torch.cuda.synchronize();elapsed=time.monotonic()-start
            input_count=int(inputs['input_ids'].shape[1]);output_count=int(output.shape[1]-input_count)
            raw=tokenizer.decode(output[0,input_count:],skip_special_tokens=False)
            error=None
            try:
                result=decode_native_calls(raw,test_entry['function'])
            except (ValueError,TypeError,KeyError,IndexError) as exc:
                result=raw;error=type(exc).__name__+': '+str(exc)[:300]
            metadata={'raw_output':raw,'adapter_error':error,'seed':seed,
                      'input_token_count':input_count,'output_token_count':output_count,
                      'latency':round(elapsed,3)}
            return result,metadata

        def decode_ast(self,result,language,has_tool_call_tag):
            if not isinstance(result,list):raise ValueError('native tool call could not be decoded')
            return result
    return LFM3Handler
