"""Render an offline, self-contained human-review form."""
from html import escape
import json


def render_review_html(packet):
    """Show full records and export reviewer-entered decisions as JSONL.

    Values from dataset records are HTML-escaped; no remote scripts or network
    calls are used. The page records a declaration, not authenticated identity.
    """
    sections = []
    for index, entry in enumerate(packet):
        review, record = entry['review'], entry['record']
        candidate = escape(str(review['candidate_id']), quote=True)
        heading = escape(str(review['source']) + ' — ' + str(review['stratum']))
        body = escape(json.dumps(record, ensure_ascii=False, indent=2, default=str))
        sections.append(
            f'<details class="item" data-id="{candidate}"><summary>{index+1}. {heading}</summary>'
            f'<pre>{body}</pre><label>Decision <select><option value="">Pending</option>'
            '<option value="accept">Accept</option><option value="reject">Reject</option>'
            '<option value="needs_review">Needs review</option></select></label>'
            '<label>Evidence and notes <textarea rows="3"></textarea></label></details>')
    return '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgentForge M4 human review</title><style>
body{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17212b}
label{display:block;margin:.7rem 0}textarea{display:block;width:98%}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f7;padding:1rem;max-height:28rem;overflow:auto}
details{border:1px solid #cbd2d9;border-radius:.4rem;margin:.6rem 0;padding:.7rem}summary{cursor:pointer;font-weight:600}button{padding:.6rem 1rem}
</style></head><body><h1>AgentForge M4 human review</h1>
<p>Review the full records and record a decision with evidence. All entries begin pending. This page runs offline; it does not transmit data. A name is a declaration, not authenticated identity.</p>
<label>Human reviewer name <input id="reviewer" autocomplete="name"></label>
<button id="download" type="button">Download entered decisions</button>
<p id="status" role="status"></p>''' + ''.join(sections) + '''
<script>
document.getElementById('download').addEventListener('click',()=>{
 const name=document.getElementById('reviewer').value.trim();
 const status=document.getElementById('status');
 if(!name){status.textContent='Enter the human reviewer name first.';return;}
 const out=[];
 for(const item of document.querySelectorAll('.item')){
   const decision=item.querySelector('select').value;
   if(!decision)continue;
   const notes=item.querySelector('textarea').value.trim();
   if(!notes){status.textContent='Add evidence and notes for every entered decision.';item.open=true;return;}
   out.push(JSON.stringify({candidate_id:item.dataset.id,decision,reviewer_type:'human',reviewer:name,notes}));
 }
 if(!out.length){status.textContent='Enter at least one decision.';return;}
 const blob=new Blob([out.join('\\n')+'\\n'],{type:'application/x-ndjson'});
 const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='m4-human-decisions.jsonl';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
 status.textContent='Downloaded '+out.length+' decisions. Unentered or needs-review items remain pending.';
});
</script></body></html>'''
