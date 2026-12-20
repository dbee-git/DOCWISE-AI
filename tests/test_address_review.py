import unittest
from docwise.address import suggest
from docwise.document import Word
from docwise.extraction import baseline


class AddressReview(unittest.TestCase):
    def test_fragment_is_optional(self):
        words = [Word(t, 1, i) for i,t in enumerate(
            ['ABC SHOP', '12 Jalan Merah', '81100 Johor Bahru', 'TEL: 0123456789'], 1)]
        fields = baseline(words)
        suggest(words, fields)
        addr = fields['address']
        self.assertIsNone(addr['value'])
        choice, = addr['alternatives']
        self.assertEqual(choice['value'], '12 Jalan Merah 81100 Johor Bahru')
        self.assertEqual([w['index'] for w in choice['evidence']], [1,2])

    def test_keep_existing(self):
        fields = {'address': {'status':'review','value':'19 Park Road'}}
        suggest([], fields)
        self.assertEqual(fields['address']['value'], '19 Park Road')

    def test_empty(self):
        fields = baseline([])
        suggest([], fields)
        self.assertEqual(fields['address']['alternatives'], [])
