"""Novel source contracts for section retrieval, independent of the public corpus."""
from pathlib import Path
import tempfile
import unittest

from memory_bench.memory.ai_memory_book_sections import AIMemoryBookSectionsProvider, PORTER, Porter
from memory_bench.models import Document
from memory_bench.utils import count_tokens


class SectionsTests(unittest.TestCase):
    def provider(self, documents):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        provider = AIMemoryBookSectionsProvider()
        provider.prepare(Path(temporary.name))
        provider.ingest(documents)
        return provider

    def verify(self, provider, documents, query, user=None, limit=5, budget=4096):
        hits, raw = provider.retrieve(query, k=limit, user_id=user, filters={'max_tokens':budget})
        self.assertLessEqual(len(hits),limit)
        self.assertLessEqual(count_tokens('\n\n'.join(h.content for h in hits)),budget)
        origins={(d.user_id,d.id):d.content for d in documents}
        seen=[]
        for hit, rec in zip(hits,raw['selected_source_spans'],strict=True):
            self.assertEqual(hit.user_id,user)
            self.assertEqual(hit.source_ids,[hit.id])
            (a,b),=rec['spans']
            self.assertEqual(hit.content,origins[user,hit.id][a:b])
            self.assertFalse(any(a<y and x<b for x,y in seen))
            seen.append((a,b))
        return hits,raw

    def test_two_acronyms_resolve_and_scope(self):
        documents=[Document('none','Routine policy and equipment package',user_id='A'),
          Document('opaque','Exhibit Handling Contract\nRainwater Bureau\nPackage terms.',user_id='A'),
          Document('opaque','Exhibit Handling Contract\nRainwater Bureau\nPrivate package.',user_id='B')]
        p=self.provider(documents)
        hits,_=self.verify(p,documents,'RB_EHC package; What are its terms?',user='A')
        self.assertEqual([h.id for h in hits],['opaque'])
        self.assertFalse(p.retrieve('RB_EHC package; What are its terms?',user_id='absent')[0])

    def test_exact_heading_context_and_disjoint_sources(self):
        filler='Routine observations are stored for each visit. '*550
        text=('Hollyfern observatory\n'+filler+'\nSection 4.2 Calibration Rotation.\n'
              +'The sensor is recalibrated after every twelfth moon. '*25+'\n'+filler
              +'\nSection 7.3 Archive Lifecycle.\n'+'A recorder keeps readings for six winters. '*25
              +'\n'+filler)
        documents=[Document('x',text)]
        p=self.provider(documents)
        hits,_=self.verify(p,documents,'Hollyfern; Which calibration rotation applies?',limit=5,budget=1100)
        self.assertTrue(any('Section 4.2 Calibration Rotation.'in h.content for h in hits))
        self.assertTrue(any('twelfth moon'in h.content for h in hits))
        self.assertEqual(len(hits),5)

    def test_unicode_tiny_and_whole_source(self):
        documents=[Document('q','Lupin 🌼 水. '*200)]
        p=self.provider(documents)
        for budget in (0,1,2,9,42,190,4096):
            self.verify(p,documents,'Lupin; 水 readings',budget=budget)
        whole,_=self.verify(p,documents,'Lupin',budget=4096)
        self.assertEqual(whole[0].content,documents[0].content)
        self.assertFalse(p.retrieve('Lupin',k=0)[0])
        with self.assertRaises(ValueError):p.retrieve('Lupin',filters={'max_tokens':-1})
        with self.assertRaises(ValueError):p.retrieve('Lupin',k=51)

    def test_source_ids_do_not_rank(self):
        documents=[Document('HiddenRainbow','Caldera notebook with travel notes')]
        p=self.provider(documents)
        self.assertFalse(p.retrieve('HiddenRainbow; travel notes')[0])
        self.assertTrue(p.retrieve('Caldera; travel notes')[0])

    def test_porter_uses_sqlite_normalization(self):
        one,two=PORTER(['reporting','reports'])
        self.assertEqual(one,two)
        self.assertEqual(PORTER(['reporting','reports']),[one,two])

    def test_porter_cache_eviction_keeps_requested_existing_words(self):
        porter=Porter()
        porter(['reporting']+[f'vocabulary{i}' for i in range(65535)])
        self.assertEqual(len(porter.cache),65536)
        result=porter(['reporting','reports','reporting'])
        self.assertEqual(result,['report','report','report'])
        self.assertEqual(len(porter.cache),2)
        self.assertEqual(porter(['reporting','reports']),result[:2])

if __name__=='__main__':unittest.main()
