"""Run: python test_issuer_market_cap.py"""
import pandas as pd
import numpy as np
from issuer_market_cap import build_issuer_market_cap, rank_industry_group_top1
from example_usage import class_ledger

old, new = '2026-10-15', '2026-11-27'
data = []
for day in [old, new]:
    data.extend([
        dict(gvkey='002176',iid='02',ticker='BRK.B',time_d=day,prc=580.79,mve_c=580.79*1_403_806_000,mve_gvkey=580.79*1_403_806_000+872790*480000,gics_industry='402010'),
        dict(gvkey='075821',iid='01',ticker='SPCX',time_d=day,prc=133.59,mve_c=133.59*8_085_583_000,mve_gvkey=133.59*8_085_583_000,gics_industry='501010'),
        dict(gvkey='160329',iid='01',ticker='GOOGL',time_d=day,prc=274.96,mve_c=274.96*5_868_000_000,mve_gvkey=274.96*5_868_000_000+272.44*5_527_000_000,gics_industry='502030'),
    ])
raw = pd.DataFrame(data)
prices=[]
for day in [old, new]:
    prices.extend([
        dict(gvkey='075821',iid='01',time_d=day,proxy_prc=133.59,baseline_shares=8_085_583_000,included_in_base=True),
        dict(gvkey='160329',iid='01',time_d=day,proxy_prc=274.96,baseline_shares=5_868_000_000,included_in_base=True),
        dict(gvkey='160329',iid='03',time_d=day,proxy_prc=272.44,baseline_shares=5_527_000_000,included_in_base=True),
    ])
prices = pd.DataFrame(prices)
res, audit = build_issuer_market_cap(raw, class_ledger, prices, gics_col='gics_industry')
post = res.loc[res['time_d'] == pd.Timestamp(new)].set_index('ticker')
pre = res.loc[res['time_d'] == pd.Timestamp(old)].set_index('ticker')
assert np.isclose(post.loc['SPCX','issuer_market_cap_est'], (8_240_000_000+5_339_000_000)*133.59)
assert np.isclose(post.loc['GOOGL','issuer_market_cap_est'], (5_888_000_000+828_000_000)*274.96+5_578_000_000*272.44)
assert np.isclose(post.loc['BRK.B','issuer_market_cap_est'], post.loc['BRK.B','mve_gvkey'])
assert (pre['issuer_market_cap_est'] == pre['mve_gvkey']).all(), 'lookahead leak'
assert post.loc['SPCX','cap_status'] == 'SEC_CLASS_SNAPSHOT_ESTIMATE'
assert post.loc['BRK.B','cap_status'] == 'LISTED_ONLY_NOT_VERIFIED'
top, ranking = rank_industry_group_top1(res)
assert len(top) == 6
assert all(top['rank_status'].str.startswith('PROVISIONAL'))

# Missing listed proxy -> incomplete, not silent correction.
prices2 = prices.loc[~((prices['gvkey']=='160329')&(prices['iid']=='03'))]
res2, audit2 = build_issuer_market_cap(raw, class_ledger, prices2, gics_col='gics_industry')
assert res2.loc[(res2['ticker']=='GOOGL') & (res2['time_d']==pd.Timestamp(new)), 'cap_status'].iat[0] == 'INCOMPLETE_KNOWN_CLASS'
# Four-digit GICS group codes must NOT be padded to six digits.
raw4 = raw.copy()
raw4['ggroup'] = raw4['gics_industry'].str[:4]
res4, _ = build_issuer_market_cap(raw4, class_ledger, prices, gics_col='ggroup')
assert set(res4['gics_industry_group']) == {'4020', '5010', '5020'}
assert all(res4['gics_industry_group'].str.len() == 4)

# Two-digit GICS sectors should fail rather than silently producing wrong ranks.
raw2 = raw4.copy()
raw2['gsector'] = raw2['ggroup'].str[:2]
try:
    build_issuer_market_cap(raw2, class_ledger, prices, gics_col='gsector')
except ValueError as exc:
    assert '4-digit groups' in str(exc)
else:
    raise AssertionError('2-digit sector was incorrectly accepted')

# An explicit six-digit industry must agree with a supplied 4-digit group.
raw_mismatch = raw4.copy()
raw_mismatch.loc[0, 'ggroup'] = '3030'
try:
    build_issuer_market_cap(raw_mismatch, class_ledger, prices, gics_col='gics_industry')
except ValueError as exc:
    assert 'mismatch' in str(exc)
else:
    raise AssertionError('Disagreeing GICS industry and group were silently accepted')

print('PASS: 2026-11-27 values, PIT delay, GICS 4/6-digit grouping, missing-price flag')
print(post[['mve_gvkey','listed_share_adjustment_me','unlisted_me_est','issuer_market_cap_est','cap_status']])
