import unittest
from agentforge.holdout_isolation import audit_exact


class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.held=[{'pool':'stateful','case':{'id':'h','goal':'Reserve room A','write_tool':'reserve_room','status_tool':'room_status'}}]
        self.pilot={'train':[{'id':'t','messages':[{'role':'user','content':'Find a document'}],
                              'tools':[{'type':'function','function':{'name':'read_file'}}]}]}

    def test_exact_matches_and_incomplete_source_fail_closed(self):
        self.assertEqual(audit_exact(self.held,self.pilot)['status'],'exact_checks_passed')
        for field,value in [('goal','  RESERVE   room a '),('name','RESERVE_ROOM'),('id','h')]:
            source={'id':'t','messages':[{'role':'user','content':'Find a document'}],
                    'tools':[{'type':'function','function':{'name':'read_file'}}]}
            if field=='goal':source['messages'][0]['content']=value
            elif field=='name':source['tools'][0]['function']['name']=value
            else:source['id']=value
            self.assertEqual(audit_exact(self.held,{'train':[source]})['status'],'review_required')
        self.assertEqual(audit_exact(self.held,{'train':[{'id':'t'}]})['status'],'review_required')
        with self.assertRaises(ValueError):
            audit_exact([{'case':dict(self.held[0]['case'],goal='   ')}],self.pilot)
