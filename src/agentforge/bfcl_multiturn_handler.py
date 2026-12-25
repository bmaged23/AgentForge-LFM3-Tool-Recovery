"""Narrow LFM3 multi-turn adapter for a reviewed BFCL fixture backend.

BFCL's pinned executor uses eval. This adapter only emits allowlisted, bounded
literal calls and is intended solely for explicitly reviewed in-memory fixtures.
"""
import re
import time
from .bfcl_adapter import decode_native_calls,tool_schema
from .bfcl_safe_execute import safe_calls


def _final_text(raw):
    clean=re.sub(r'<think>.*?</think>','',raw,flags=re.DOTALL).strip()
    if '</think>' in clean and '<think>' not in clean:clean=clean.split('</think>',1)[1].strip()
    return clean.replace('<|im_end|>','').replace('<|endoftext|>','').strip()


def make_multiturn_handler(base_handler,tokenizer,model,torch,seed_by_id,settings,allowed_names,allowed_case_ids,raw_sink=None):
    """Create a guarded BFCL handler for explicitly allowlisted fixture cases."""
    allowed_names=frozenset(allowed_names);allowed_case_ids=frozenset(allowed_case_ids)
    safe_calls([],allowed_names)
    if not allowed_case_ids or set(seed_by_id)!=set(allowed_case_ids):raise ValueError('case seeds do not match allowlist')
    if type(settings.get('max_generations')) is not int or not 1<=settings['max_generations']<=20:
        raise ValueError('invalid generation budget')
    class MultiTurnLFM3Handler(base_handler):
        def inference(self,test_entry,include_input_log,exclude_state_log):
            case_id=test_entry.get('id')
            if case_id not in allowed_case_ids or test_entry.get('involved_classes')!=['GorillaFileSystem']:
                raise ValueError('unreviewed case or fixture backend')
            seed=seed_by_id[case_id]
            if type(seed) is not int or not 0<=seed<2**32:raise ValueError('invalid case seed')
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            self._case_id=case_id;self._raw_outputs=[];self._generations=0
            result,metadata=super().inference(test_entry,include_input_log,exclude_state_log)
            metadata['raw_outputs']=self._raw_outputs;metadata['seed']=seed
            return result,metadata

        def _pre_query_processing_FC(self,inference_data,test_entry):
            inference_data['messages']=[]
            return inference_data

        def _compile_tools(self,inference_data,test_entry):
            functions=test_entry['function'];names=[f['name'] for f in functions]
            if len(names)!=len(set(names)) or not set(names).issubset(allowed_names):raise ValueError('undeclared tool')
            inference_data['functions']=functions
            inference_data['tools']=[tool_schema(function) for function in functions]
            return inference_data

        def _query_FC(self,inference_data):
            if self._generations>=settings['max_generations']:raise RuntimeError('per-case generation budget exceeded')
            self._generations+=1
            inputs=tokenizer.apply_chat_template(inference_data['messages'],tools=inference_data['tools'],
                enable_thinking=settings['enable_thinking'],add_generation_prompt=True,
                tokenize=True,return_dict=True,return_tensors='pt').to('cuda:0')
            torch.cuda.synchronize();start=time.monotonic()
            with torch.inference_mode():
                output=model.generate(**inputs,max_new_tokens=settings['max_new_tokens'],do_sample=settings['do_sample'],
                    temperature=settings['temperature'],top_k=settings['top_k'],
                    repetition_penalty=settings['repetition_penalty'],use_cache=settings['use_cache'])
            torch.cuda.synchronize();elapsed=time.monotonic()-start
            count=int(inputs['input_ids'].shape[1]);raw=tokenizer.decode(output[0,count:],skip_special_tokens=False)
            self._raw_outputs.append(raw)
            if raw_sink is not None:
                raw_sink({'id':self._case_id,'generation':self._generations,'raw_output':raw,
                          'input_tokens':count,'output_tokens':int(output.shape[1]-count),'seconds':round(elapsed,3)})
            try:
                decoded=decode_native_calls(raw,inference_data['functions'])
                safe_calls(decoded,allowed_names)
            except (ValueError,TypeError,KeyError,IndexError):decoded=raw
            return {'raw':raw,'decoded':decoded,'input_token':count,'output_token':int(output.shape[1]-count)},elapsed

        def _parse_query_response_FC(self,response):
            decoded=response['decoded']
            ids=['call_'+str(self._generations)+'_'+str(i) for i in range(len(decoded))] if isinstance(decoded,list) else []
            return {'model_responses':decoded,'raw_output':response['raw'],'tool_call_ids':ids,
                    'input_token':response['input_token'],'output_token':response['output_token']}

        def add_first_turn_message_FC(self,data,messages):
            data['messages'].extend(messages);return data

        def _add_next_turn_user_message_FC(self,data,messages):
            data['messages'].extend(messages);return data

        def _add_assistant_message_FC(self,data,response):
            decoded=response['model_responses']
            if isinstance(decoded,list):
                calls=[]
                for call,call_id in zip(decoded,response['tool_call_ids']):
                    name,args=next(iter(call.items()))
                    calls.append({'id':call_id,'type':'function','function':{'name':name,'arguments':args}})
                data['messages'].append({'role':'assistant','content':'','tool_calls':calls})
            else:data['messages'].append({'role':'assistant','content':_final_text(response['raw_output'])})
            return data

        def _add_execution_results_FC(self,data,results,response):
            ids=response['tool_call_ids']
            if len(ids)!=len(results):raise ValueError('tool result count mismatch')
            for result,call_id in zip(results,ids):
                data['messages'].append({'role':'tool','tool_call_id':call_id,'content':str(result)})
            return data

        def decode_execute(self,result,has_tool_call_tag):
            if not isinstance(result,list):raise ValueError('not a native tool call')
            return safe_calls(result,allowed_names)

        def decode_ast(self,result,language,has_tool_call_tag):
            raise ValueError('single-turn AST scoring is not supported by this handler')
    return MultiTurnLFM3Handler
