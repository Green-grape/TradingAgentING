from tradingagents.dataflows.vendors.sec_pit_facts import select_facts


def test_filings_and_amendments_are_selected_only_after_publication():
    facts = {'facts': {'us-gaap': {'Assets': {'units': {'USD': [
        {'end': '2025-03-31', 'val': 100, 'accn': 'a'},
        {'end': '2025-03-31', 'val': 110, 'accn': 'b'},
        {'end': '2025-03-31', 'val': 900, 'accn': 'unknown'},
    ]}}}}}
    filings = {'a': {'filed_date': '2025-05-01', 'accepted_at': '2025-05-01T20:30:00Z'},
               'b': {'filed_date': '2025-06-01', 'accepted_at': None}}
    def values(d):
        return select_facts(facts, filings, 'us-gaap', 'Assets', 'USD', d, 'TSLA', '0001318605')
    assert values('2025-05-01') == []
    assert values('2025-05-02')[0]['value'] == 100
    assert values('2025-06-01')[0]['value'] == 100
    assert values('2025-06-02')[0]['value'] == 110
    assert values('2025-06-02')[0]['accession_number'] == 'b'


def test_conflicting_contexts_do_not_choose_arbitrary_value():
    facts = {'facts': {'dei': {'EntityCommonStockSharesOutstanding': {'units': {'shares': [
        {'end': '2025-03-31', 'val': 100, 'accn': 'a'},
        {'end': '2025-03-31', 'val': 200, 'accn': 'a'},
    ]}}}}}
    assert not select_facts(facts, {'a': {'filed_date': '2025-04-01'}}, 'dei',
                            'EntityCommonStockSharesOutstanding', 'shares', '2025-05-01', 'TSLA', '0001318605')
