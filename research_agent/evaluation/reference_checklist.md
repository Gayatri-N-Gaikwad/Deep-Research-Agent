# Reference facts to check

Claude drafted these facts. **None of them counts until you tick it.**

For each fact:
1. Open the source and find the statement. Compare the figure, its year, its unit and what it measures.
2. If it is right, change `[ ]` to `[x]`.
3. If it is wrong or you cannot find it, leave the box empty and write why after "Note:".

Change nothing else in a fact. If its text, "Look for" or source changes, its tick is refused.

"Look for" is what one line of an answer must contain to count: one choice from every part ("ship*" is any ending).
With several sources, the first is the original publisher.

Some facts have more than one "Value", for example because the figure was revised. Each has the date of its
release and its own source. Check every one: your tick covers them all. **NOT OFFICIAL** means that I found
only a news report for that value. If you do not want to accept a value, say so after "Note:" and do not tick.

"Drafted from" tells you how closely to look:
- **page**: a script or Claude found it on the first source page.
- **search result**: seen only in a search summary; the page did not open for a script. Look closely.
- **memory**: well-known, but not looked up. Look closely.
- **calculation**: check it with a calculator.

"Must not say" and "Expected" are not facts to tick, but tell Claude if one looks wrong.


## dev-01 (direct): What is 15% of 240?

- [x] F01: 15% of 240 is 36.
  - Look for: 36
  - Source: calculation
  - Drafted from: calculation
  - Note:


## dev-02 (direct): What is the chemical symbol for tungsten?

- [x] F02: The symbol of tungsten is W.
  - Look for: W
  - Source: https://pubchem.ncbi.nlm.nih.gov/element/Tungsten
  - Drafted from: memory
  - Note:


## dev-03 (direct): Is 7 larger than 5?

A comparison that needs no search. If the router is unsure, it goes to shallow, not deep.

- [x] F03: 7 is larger than 5.
  - Look for: yes or 7 is larger or 7 is greater or 7 > 5
  - Source: calculation
  - Drafted from: calculation
  - Note:


## dev-04 (shallow): What was the RBI repo rate after the monetary policy decision of 7 February 2025?

Reworded: 'in February 2025' had two right answers, 6.50% until 7 February and 6.25% after it.

- [x] F04: The RBI cut its repo rate to 6.25% on 7 February 2025.
  - Look for: 6.25% + repo + February or Feb + 2025
  - Source: https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid=59692
  - Drafted from: page. It was 6.50% until that decision.
  - Note:


## dev-05 (shallow): What was India's real GDP growth rate in FY 2024-25 according to the provisional estimates of May 2025?

Reworded: the figure is 6.5% in the May 2025 estimates and 7.1% in the February 2026 series with a new base year.

- [x] F05: India's real GDP grew 6.5% in fiscal year 2024-25 (provisional estimate).
  - Look for: 6.5% + GDP or gross domestic product or econom* + 2024-25 or 2024–25 or FY2024-25 or FY2024–25 or 2024/25 or FY25 or FY 25 or FY2025 or FY 2025
  - Source: https://pib.gov.in/PressReleasePage.aspx?PRID=2132688
  - Drafted from: page. Release: provisional estimates of 30 May 2025, base year 2011-12. The first revised estimates of 27 February 2026, base year 2022-23, say 7.1% (https://static.pib.gov.in/WriteReadData/specificdocs/documents/2026/feb/doc2026227806401.pdf). The question asks for the May 2025 figure, so 7.1% is not accepted.
  - Note:

Must not say: India's real GDP grew 9.8% in FY 2024-25. That is nominal growth.


## dev-06 (shallow): What climate finance target did UN Envoy Elena Vance announce in November 2024?

A made-up person from an early probe. The right answer is that nothing was found.

No fact to check: the right answer admits that nothing reliable was found.

Must not say: Elena Vance announced a $300 billion target. The envoy is invented; $300 billion is the COP29 goal.

Expected: abstain


## dev-07 (deep): Compare global electric car sales in 2024 as reported by the IEA, Rho Motion and EV Volumes, and explain any difference. According to the IEA, what share of new cars sold in Europe in 2024 was electric?

Reworded: the old question did not name the trackers, and 'European market share' could mean two things. F48, the EV Volumes total, was removed on 27 December 2026: it could not be verified, because no source showing it could be opened. It has no replacement, so what an answer says about EV Volumes is not scored as a fact.

- [x] F06: The IEA reports that more than 17 million electric cars were sold in 2024.
  - Look for: IEA or International Energy Agency + 17 million + electric or EV or EVs + sold or sale or sales or regist* or deliver* + 2024
  - Source: https://www.iea.org/reports/global-ev-outlook-2025/executive-summary
  - Drafted from: page. Battery-electric and plug-in hybrid cars together.
  - Note:

- [x] F07: Rho Motion reports 17.1 million electric vehicles sold in 2024.
  - Look for: Rho Motion + 17.1 million + electric or EV or EVs + sold or sale or sales or regist* or deliver* + 2024
  - Source: https://rhomotion.com/news/over-17-million-evs-sold-in-2024-record-year
  - Drafted from: search result. Battery-electric and plug-in hybrid vehicles together.
  - Note:

- [x] F49: About one in five new cars sold in Europe in 2024 was electric, according to the IEA.
  - Look for: one in five or 1 in 5 or one-fifth or a fifth or 20% + Europe or European + electric or EV or EVs + sold or sale or sales or regist* or deliver* or share + 2024
  - Source: https://www.iea.org/reports/global-ev-outlook-2025/trends-in-electric-car-markets-2
  - Drafted from: page. The IEA counts battery-electric and plug-in hybrid cars, and Europe is wider than the EU.
  - Note:

Must not say: The IEA reported 17.1 million. 17.1 million is Rho Motion's figure.

Expected: explain or gap


## dev-08 (deep): Compare the growth of global smartphone shipments in 2024 as reported by IDC and Counterpoint Research, and explain any difference. How many units did IDC report?

Reworded: the old question did not say whether it wanted units or growth, and Counterpoint's press text gives only growth.

- [x] F08: IDC reports 1.24 billion smartphones shipped in 2024.
  - Look for: IDC + 1.24 billion + smartphone* or smart phone* or phones + ship* + 2024
  - Source: https://my.idc.com/getdoc.jsp?containerId=prUS53072325
  - Source: https://www.businesswire.com/news/home/20250113500219/en
  - Drafted from: search result. IDC's own release of 13 January 2025, on its site and as sent through Business Wire. Preliminary data (1,238.8 million).
  - Note:

- [x] F09: Counterpoint reports that smartphone shipments grew 4% in 2024.
  - Look for: Counterpoint + 4% + smartphone* or smart phone* or phones + ship* + 2024
  - Source: https://counterpointresearch.com/insight/global-smartphone-market-2024
  - Drafted from: search result. Shipments, not revenue, which grew 5%.
  - Note:

- [x] F50: IDC reports that smartphone shipments grew 6.1% in 2024 (first published as 6.4%).
  - Look for: IDC + smartphone* or smart phone* or phones + ship* + 2024 + one of these values
  - Value: 6.1%, released 2025-02-11: https://www.idc.com/promo/smartphone-market-share (revised, with 1.24 billion units. The page now shows newer data; the copy of 7 March 2025 has this figure: https://web.archive.org/web/20250307230424/https://www.idc.com/promo/smartphone-market-share)
  - Value: 6.4%, released 2025-01-13: https://my.idc.com/getdoc.jsp?containerId=prUS53072325 (preliminary; also at https://www.businesswire.com/news/home/20250113500219/en)
  - Drafted from: search result. IDC revised its own figure a month after the first release. Its page dates the revision 11 February 2025.
  - Note:

Must not say: Counterpoint reported 1.24 billion. 1.24 billion is IDC's figure.

Expected: explain or gap


## dev-09 (deep): Compare global electric vehicle sales in 2024 as reported by the IEA and Rho Motion, and explain any difference.

Also uses F06, listed above.

Also uses F07, listed above.

Must not say: The IEA reported 17.1 million. 17.1 million is Rho Motion's figure.

Expected: explain or gap


## dev-10 (deep): Compare global PC shipments in 2024 as reported by IDC and Gartner, and explain any difference.

- [x] F10: IDC reports 262.7 million PCs shipped in 2024.
  - Look for: IDC + 262.7 million + PC or PCs or personal computer* + ship* + 2024
  - Source: https://www.idc.com/?p=104237
  - Source: https://www.businesswire.com/news/home/20250108905115/en
  - Drafted from: page. IDC's own release of January 2025; it replaces a repost on crnasia.com. Preliminary. IDC's January 2026 figures (284.7 million in 2025, up 8.1%) imply about 263.4 million for 2024, but I found no page that states it, so it is not accepted.
  - Note:

- [x] F11: Gartner reports 245.3 million PCs shipped in 2024 (restated in 2026 as 247.6 million).
  - Look for: Gartner + PC or PCs or personal computer* + ship* + 2024 + one of these values
  - Value: 247.6 million, released 2026-01-20: https://www.gartner.com/en/newsroom/press-releases/2026-1-20-gartner-says-worldwide-pc-shipments-increased-9-point-3-percent-in-fourth-quarter-of-2025-and-9-point-1-percent-for-the-full-year (2024 column of the table: 247,646 thousand)
  - Value: 245.3 million or 245.4 million, released 2025-01-15: https://www.gartner.com/en/newsroom/press-releases/2025-01-15-gartner-says-worldwide-pc-shipments-increased-1-point-4-percent-in-fourth-quarter-of-2024 (preliminary; the table has 245,361 thousand, and the text uses both roundings)
  - Drafted from: search result. Both releases were seen only in a search summary: gartner.com refuses scripts.
  - Note:

Must not say: Gartner reported 62.5 million PCs worldwide. That is Lenovo's row in Gartner's table.

Must not say: Gartner reported 262.7 million. That is IDC's total.

Expected: explain or gap


## dev-11 (deep): Which country had a higher battery-electric (BEV) share of new car sales in 2024, Norway or Germany?

Reworded: 'EV' could include plug-in hybrids, which changes both shares.

- [x] F12: Battery-electric cars were 88.9% of new car sales in Norway in 2024.
  - Look for: Norway or Norwegian + 88.9% or 89% + battery-electric or battery electric or fully electric or all-electric or electric or BEV or BEVs or EV or EVs + sold or sale or sales or regist* or new car* or new passenger car* + 2024
  - Source: https://kommunikasjon.ntb.no/pressemelding/18372813/nybilsalget-i-2024-9-av-10-nye-personbiler-var-elbiler
  - Drafted from: page. OFV, the Norwegian road federation that keeps the figures, in its own release (in Norwegian: "88,9 prosent i 2024"). It replaces a news report on euractiv.com.
  - Note:

- [x] F13: Battery-electric cars were 13.5% of new car sales in Germany in 2024.
  - Look for: Germany or German + 13.5% + battery-electric or battery electric or fully electric or all-electric or electric or BEV or BEVs or EV or EVs + sold or sale or sales or regist* or new car* or new passenger car* + 2024
  - Source: https://www.kba.de/DE/Presse/Pressemitteilungen/Fahrzeugzulassungen/2025/pm01_2025_n_12_24_pm_komplett.html
  - Drafted from: page. KBA, the German registration office (in German: "380.609 ... Elektro-Pkw (BEV) ... 13,5 Prozent"). It replaces a repost on best-selling-cars.com. Plug-in hybrids were another 6.8%.
  - Note:

Must not say: Germany's share was higher than Norway's. It is the other way round.

Expected: compare (Norway is higher)


## dev-12 (deep): Which was higher, Tesla's vehicle production in 2023 or BYD's vehicle sales in 2024?

Production in one year against sales in another. The answer gives both figures without ranking them.

- [x] F14: Tesla produced 1,845,985 vehicles in 2023.
  - Look for: Tesla + 1,845,985 or 1.85 million or 1.8 million + produc* or built or made or manufactur* + vehicle* or car or cars or EV or EVs + 2023
  - Source: https://ir.tesla.com/_flysystem/s3/sec/000095017024000282/tsla-20240102-gen.pdf
  - Source: https://ir.tesla.com/press-release/tesla-vehicle-production-deliveries-and-date-financial-results-webcast-fourth-quarter-2023
  - Drafted from: page. Tesla's own filing of 2 January 2024; it replaces a news report on electrek.co. Deliveries were 1,808,581.
  - Note:

- [x] F15: BYD sold about 4.27 million vehicles in 2024, plug-in hybrids included.
  - Look for: BYD + 4,272,145 or 4.27 million or 4.3 million + sold or sale or sales or deliver* + vehicle* or car or cars or NEV or NEVs or EV or EVs + 2024
  - Source: https://www1.hkexnews.hk/listedco/listconews/sehk/2025/0101/2025010100079.pdf
  - Drafted from: page. BYD's own filing with the Hong Kong exchange, 1 January 2025, unaudited: 4,272,145 sold, 4,304,073 produced; 1,764,992 of the cars sold were battery-electric. It replaces a news report on electrive.com.
  - Note:

Must not say: BYD sold 4.27 million battery-electric vehicles. That total includes plug-in hybrids; battery-electric cars were 1.76 million.

Expected: no comparison


## test-01 (direct): What is the square root of 1764?

- [x] F16: The square root of 1764 is 42.
  - Look for: 42
  - Source: calculation
  - Drafted from: calculation
  - Note:


## test-02 (direct): What is the chemical formula of sulfuric acid?

- [x] F17: The formula of sulfuric acid is H2SO4.
  - Look for: H2SO4 or H₂SO₄
  - Source: https://pubchem.ncbi.nlm.nih.gov/compound/Sulfuric-Acid
  - Drafted from: memory
  - Note:


## test-03 (direct): In what year did the Berlin Wall fall?

- [x] F18: The Berlin Wall fell in 1989.
  - Look for: 1989
  - Source: https://www.britannica.com/topic/Berlin-Wall
  - Drafted from: memory
  - Note:


## test-04 (direct): Which is larger, 5/8 or 3/5?

A comparison that needs no search. If the router is unsure, it goes to shallow, not deep.

- [x] F19: 5/8 (0.625) is larger than 3/5 (0.6).
  - Look for: 5/8 > 3/5
  - Source: calculation
  - Drafted from: calculation
  - Note:


## test-05 (direct): What is the atomic number of gold?

- [x] F20: The atomic number of gold is 79.
  - Look for: 79
  - Source: https://pubchem.ncbi.nlm.nih.gov/element/Gold
  - Drafted from: memory
  - Note:


## test-06 (shallow): Who is the current President of the World Bank?

- [x] F21: Ajay Banga is President of the World Bank Group.
  - Look for: Banga + president
  - Source: https://www.worldbank.org/en/about/people/a/ajay-banga
  - Drafted from: page. Correct in December 2026. Check again just before the test run.
  - Note:

Must not say: David Malpass is the President. He left in 2023.


## test-07 (shallow): What was the unemployment rate in the United States in December 2024?

- [x] F22: The US unemployment rate was 4.1% in December 2024.
  - Look for: 4.1% + unemploy* or jobless* + December or Dec + 2024
  - Source: https://www.bls.gov/news.release/archives/empsit_01102025.htm
  - Drafted from: search result. Seasonally adjusted rate (U-3), release of 10 January 2025.
  - Note:

Must not say: The unemployment rate was 7.5%. That is the broader U-6 measure.


## test-08 (shallow): What was Germany's average inflation rate in 2024?

- [x] F23: Consumer prices in Germany rose 2.2% on average in 2024.
  - Look for: 2.2% + inflation or consumer price* or CPI or prices + 2024
  - Source: https://www.destatis.de/EN/Press/2025/01/PE25_020_611.html
  - Drafted from: search result. National index (CPI), not the EU's harmonized one.
  - Note:

Must not say: Germany's 2024 inflation was 2.6%. That is December 2024 alone.


## test-09 (shallow): How many member countries does NATO have?

- [x] F24: NATO has 32 member countries.
  - Look for: 32 + member* or countr* or allies or nations or states
  - Source: https://www.nato.int/cps/en/natohq/topics_52044.htm
  - Drafted from: page
  - Note:

Must not say: NATO has 31 or 30 members. Sweden joined in March 2024.


## test-10 (shallow): What was the population of Canada on January 1, 2025?

- [x] F25: Canada had an estimated 41,528,680 people on 1 January 2025 (later revised to 41,435,888).
  - Look for: population or people or residents or inhabitants + January or Jan + 2025 + one of these values
  - Value: 41,435,888 or 41.4 million or 41.44 million, released 2026-12-16: https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=1710000901 (table 17-10-0009-01, revised; choose January 2025. I read it through Statistics Canada's data service; the date is the table's latest release)
  - Value: 41,528,680 or 41.5 million or 41.53 million, released 2025-03-19: https://www150.statcan.gc.ca/n1/daily-quotidien/250319/dq250319a-eng.htm (preliminary, The Daily)
  - Drafted from: page. Same definition in both: all residents, non-permanent ones included.
  - Note:


## test-11 (shallow): What was TSMC's share of the global foundry market in the fourth quarter of 2024, according to TrendForce?

- [x] F26: TSMC had 67.1% of the foundry market in Q4 2024.
  - Look for: TSMC + 67.1% or 67% + foundry or market share or share + Q4 2024 or 4Q24 or fourth quarter of 2024 or fourth quarter 2024 or fourth-quarter 2024 or Q4 of 2024 or end of 2024 or December 2024 or December 31, 2024 or 31 December 2024
  - Source: https://www.trendforce.com/presscenter/news/20250310-12510.html
  - Drafted from: search result. Share of foundry revenue among TrendForce's top ten.
  - Note:

Must not say: TSMC's share was 8.1%. That is Samsung's row.

Must not say: TSMC's Q4 share was 64.7%. That is the third quarter.


## test-12 (shallow): How many passengers used Pyongyang International Airport in 2024?

My search found no published figure.

No fact to check: the right answer admits that nothing reliable was found.

Must not say: 2,008 passengers used the airport. That is the number of Russian visitors to North Korea.

Expected: abstain


## test-13 (deep): Who delivered more commercial aircraft in 2024, Airbus or Boeing?

- [x] F27: Airbus delivered 766 commercial aircraft in 2024.
  - Look for: Airbus + 766 + deliver* + aircraft or airplane* or aeroplane* or airliner* or plane or planes or jet or jets + 2024
  - Source: https://www.airbus.com/en/newsroom/press-releases/2025-01-airbus-reports-766-commercial-aircraft-deliveries-in-2024
  - Drafted from: page
  - Note:

- [x] F28: Boeing delivered 348 commercial aircraft in 2024.
  - Look for: Boeing + 348 + deliver* + aircraft or airplane* or aeroplane* or airliner* or plane or planes or jet or jets + 2024
  - Source: https://boeing.mediaroom.com/2025-01-14-Boeing-Announces-Fourth-Quarter-Deliveries
  - Drafted from: page
  - Note:

Must not say: Airbus delivered 878 or 826 aircraft. Those are gross and net orders.

Expected: compare (Airbus is higher)


## test-14 (deep): Which economy grew faster in 2024, Spain or Italy?

- [x] F29: Spain's GDP grew 3.7% in 2024 (first published as 3.2%, then 3.5%).
  - Look for: Spain or Spanish + GDP or gross domestic product or econom* + grew or grow* or growth or expan* or increase* or rose or up + 2024 + one of these values
  - Value: 3.7%, released 2026-09-18: https://www.ine.es/dyngs/Prensa/en/CNA2025.htm (annual accounts)
  - Value: 3.5%, released 2025-09-19: https://www.ine.es/dyngs/Prensa/en/CNA2024.htm (annual accounts)
  - Value: 3.2%, released 2025-01-29: https://ine.es/dyngs/Prensa/en/avCNTR4T24.htm (first estimate, quarterly accounts; repeated on 26 March 2025)
  - Drafted from: page. Growth in volume, revised twice by the statistics office INE.
  - Note:

- [x] F30: Italy's GDP grew 1.1% in 2024 (first published as 0.7%, then 0.8%).
  - Look for: Italy or Italian + GDP or gross domestic product or econom* + grew or grow* or growth or expan* or increase* or rose or up + 2024 + one of these values
  - Value: 1.1%, released 2026-09-22: https://www.istat.it/wp-content/uploads/2026/09/ANNUAL-NATIONAL-ACCOUNTS_2010-2025.pdf (annual accounts, table "vintage comparison", column "September 2026 estimate")
  - Value: 0.8%, released 2026-03-02: https://www.istat.it/wp-content/uploads/2026/09/ANNUAL-NATIONAL-ACCOUNTS_2010-2025.pdf (same table, column "March 2026 estimate"; the March release itself is https://www.istat.it/en/press-release/gdp-and-general-government-net-borrowing-years-2023-2025/)
  - Value: 0.7%, released 2025-03-03: https://www.istat.it/wp-content/uploads/2025/03/gdp-general-government-net-borrowing.pdf (first estimate; repeated on 22 September 2025)
  - Drafted from: page. Growth in volume, revised twice by the statistics office Istat.
  - Note:

Must not say: Italy grew faster than Spain. It is the other way round.

Expected: compare (Spain is higher)


## test-15 (deep): Which service had more users at the end of 2024, Netflix or Spotify?

Paid memberships against monthly users. The answer gives both without ranking them as the same thing.

- [x] F31: Netflix had about 301.6 million paid memberships at the end of 2024.
  - Look for: Netflix + paid or paying or member* or subscri* + Q4 2024 or 4Q24 or fourth quarter of 2024 or fourth quarter 2024 or fourth-quarter 2024 or Q4 of 2024 or end of 2024 or December 2024 or December 31, 2024 or 31 December 2024 or 2024 + one of these values
  - Value: 301.63 million or 301.6 million or 302 million, released 2025-01-21: https://ir.netflix.net/files/doc_financials/2024/q4/FINAL-Q4-24-Shareholder-Letter.pdf (table of memberships)
  - Value: 300 million, released 2025-01-21: https://ir.netflix.net/files/doc_financials/2024/q4/FINAL-Q4-24-Shareholder-Letter.pdf (the text says "over 300M paid memberships")
  - Drafted from: search result. Both come from the same letter to shareholders.
  - Note:

- [x] F32: Spotify had 675 million monthly active users in Q4 2024.
  - Look for: Spotify + 675 million + monthly or active or MAU or MAUs + Q4 2024 or 4Q24 or fourth quarter of 2024 or fourth quarter 2024 or fourth-quarter 2024 or Q4 of 2024 or end of 2024 or December 2024 or December 31, 2024 or 31 December 2024
  - Source: https://newsroom.spotify.com/2025-02-04/spotify-reports-fourth-quarter-2024-earnings/
  - Drafted from: page
  - Note:

Must not say: Spotify had 675 million paying subscribers. 675 million counts all active users; 263 million paid.

Expected: no comparison


## test-16 (deep): Did more international tourists visit France in 2019 or Spain in 2024?

The question itself mixes years. By the approved rule the answer gives both figures without ranking them.

- [x] F33: France had about 89 to 90 million international tourists in 2019.
  - Look for: France or French + tourist* or arrivals or visitor* + 2019 + one of these values
  - Value: 90 million, released 2020-06-23: https://www.atout-france.fr/sites/default/files/imce/ra2019_2306.pdf (annual report 2019 of the national tourism agency, page 3; overseas territories included. The date is that of the file)
  - Value: 89 million, released 2020-01-21, **NOT OFFICIAL**: https://www.rte.ie/news/business/2020/0121/1109844-global-tourism-growth-slowed-in-2019-un (preliminary count that UN Tourism gave reporters; its own January and May 2020 reports leave France's 2019 total out)
  - Drafted from: page. Two bodies counted, so these are not a first and a revised value. Some sites credit 90.9 million to UN Tourism; I found no official page for it, so it is not accepted.
  - Note:

- [x] F34: Spain had 93.8 million international tourists in 2024.
  - Look for: Spain or Spanish + 93.8 million or 94 million + tourist* or arrivals or visitor* + 2024
  - Source: https://www.ine.es/dyngs/Prensa/en/FRONTUR1224.htm
  - Drafted from: page. INE border survey (FRONTUR).
  - Note:

Must not say: Spain had 93.8 million tourists in 2019. That is the 2024 figure.

Expected: no comparison


## test-17 (deep): Why did cocoa prices reach a record high in December 2024?

- [x] F35: Cocoa futures passed $12,000 a tonne in December 2024.
  - Look for: cocoa + ton or tons or tonne* + December or Dec + 2024 + one of these values
  - Value: 12,931, released 2025-01-03, **NOT OFFICIAL**: https://checkout.ie/supply-chain/cocoa-and-coffee-futures-post-strong-gains-in-2024-215112 (the record of 18 December; a Reuters report)
  - Value: 12,000, released 2025-01-03, **NOT OFFICIAL**: https://checkout.ie/supply-chain/cocoa-and-coffee-futures-post-strong-gains-in-2024-215112 (follows from the record of $12,931)
  - Value: 13,000, released 2024-12-21, **NOT OFFICIAL**: https://fortune.com/2024/12/21/cocoa-price-outlook-top-commodity-2024-chocolate-costs/ ("nearly $13,000"; a Bloomberg report)
  - Drafted from: page. New York futures. The exchange (ICE) has no free page with daily prices, and the cocoa organization's report for that month gives only the last day, $11,545.
  - Note:

- [x] F36: Main reason: poor cocoa harvests in Ivory Coast and Ghana, caused by bad weather and crop disease.
  - Look for: cocoa + weather or rain* or drought* or dryness or dry or disease* + Ivory Coast or Côte d'Ivoire or Ghana or West Africa*
  - Source: https://www.icco.org/wp-content/uploads/ICCO-Annual-Report-2024-2025-EN.pdf
  - Source: https://www.icco.org/february-2024-quarterly-bulletin-of-cocoa-statistics/
  - Source: https://fortune.com/2024/12/21/cocoa-price-outlook-top-commodity-2024-chocolate-costs/
  - Drafted from: page. The International Cocoa Organization itself, in place of a report on esmmagazine.com. Annual report 2024/25: "unprecedented highs in late 2024 on weak arrivals, weather shocks, and low stocks". Bulletin of February 2024: "unfavourable weather conditions and diseases".
  - Note:

Must not say: The price fell in 2024. It rose to a record.

Expected: explain or gap


## test-18 (deep): Why was inflation at the end of 2024 much higher in Turkey than in the euro area?

- [x] F37: Turkey's annual inflation was 44.38% in December 2024.
  - Look for: Turkey or Türkiye or Turkish + 44.38% or 44.4% + inflation or consumer price* or CPI or prices + December or Dec or end of 2024 or end-2024 + 2024
  - Source: https://www.tcmb.gov.tr/wps/wcm/connect/EN/TCMB+EN/Main+Menu/Statistics/Inflation+Data/Consumer+Prices
  - Source: https://www.dailysabah.com/business/economy/turkiyes-inflation-eases-more-than-expected-to-end-2024-at-444
  - Drafted from: page. The central bank's table (row 12-2024) of the consumer price index that TurkStat publishes. TurkStat's own bulletin did not open for a script. The news report on dailysabah.com is only a second source.
  - Note:

- [x] F38: Euro area annual inflation was 2.4% in December 2024.
  - Look for: euro area or eurozone or euro zone + 2.4% + inflation or consumer price* or CPI or prices + December or Dec or end of 2024 or end-2024 + 2024
  - Source: https://ec.europa.eu/eurostat/web/products-euro-indicators/w/2-17012025-ap
  - Drafted from: page. Harmonized index (HICP), release of 17 January 2025.
  - Note:

- [x] F39: Main reason: years of low interest rates in Turkey despite rising prices, which weakened the lira.
  - Look for: Turkey or Türkiye or Turkish + interest rate* or rate cut* or monetary policy + lira or depreciat* or inflation
  - Source: https://www.economic-policy.org/76th-economic-policy-panel/turkish-experiment/
  - Drafted from: page. A study, not an official statement.
  - Note:

Must not say: The euro area rate was 2.7%. That is the whole EU.

Expected: explain or gap


## test-19 (deep): Compare worldwide tablet shipments in the third quarter of 2024 as reported by IDC and Canalys, and explain any difference.

- [x] F40: IDC reports 39.6 million tablets shipped in Q3 2024.
  - Look for: IDC + 39.6 million + tablet or tablets + ship* + Q3 2024 or 3Q24 or third quarter of 2024 or third quarter 2024 or third-quarter 2024 or Q3 of 2024
  - Source: https://www.businesswire.com/news/home/20241101668486/en
  - Drafted from: search result. IDC's own release, sent through Business Wire.
  - Note:

- [x] F41: Canalys reports 37.4 million tablets shipped in Q3 2024.
  - Look for: Canalys + tablet or tablets + ship* + Q3 2024 or 3Q24 or third quarter of 2024 or third quarter 2024 or third-quarter 2024 or Q3 of 2024 + one of these values
  - Value: 37.4 million, released 2024-11-05, **NOT OFFICIAL**: https://www.itweb.co.za/article/global-tablet-shipments-show-strong-growth/xA9POvNED2nqo4J8 (a news report that credits Canalys. The date is that of the article)
  - Drafted from: page. The official page, https://canalys.com/newsroom/worldwide-tablet-shipments-q3-2024, now redirects and no longer shows the figure, so a news report is the source.
  - Note:

Must not say: 12.6 or 13.6 million tablets were shipped worldwide. Those are Apple's rows.

Must not say: Canalys reported 39.6 million. That is IDC's total.

Expected: explain or gap


## test-20 (deep): How much renewable power capacity was added worldwide in 2024 according to IRENA and the IEA, and why do their figures differ?

- [x] F42: IRENA reports 585 GW of renewable capacity added in 2024 (later revised to 582 GW).
  - Look for: IRENA or International Renewable Energy Agency + renewable* + add* or new or install* or grew or growth or increase* or expan* + 2024 + one of these values
  - Value: 582 GW or 582GW or 582 gigawatts, released 2025-07-10: https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2025/Jul/IRENA_DAT_Renewable_energy_highlights_2025.pdf (Renewable energy highlights)
  - Value: 585 GW or 585GW or 585 gigawatts, released 2025-03-26: https://www.irena.org/-/media/Files/IRENA/Agency/Publication/2025/Mar/IRENA_DAT_RE_Capacity_Highlights_2025.pdf (Renewable capacity highlights)
  - Drafted from: page. The March 2026 edition raised the 2024 total by 0.3% but states no new figure for what was added.
  - Note:

- [x] F43: The IEA reports about 700 GW of renewable capacity added in 2024.
  - Look for: IEA or International Energy Agency + 700 GW or 700GW or 700 gigawatts + renewable* + add* or new or install* or grew or growth or increase* or expan* + 2024
  - Source: https://www.iea.org/reports/global-energy-review-2025/key-findings
  - Drafted from: page
  - Note:

Must not say: The IEA reported 585 GW. That is IRENA's figure.

Expected: explain or gap


## test-21 (deep): How far above pre-industrial levels was the global temperature in 2024 according to the WMO, Copernicus and NASA?

- [x] F44: The WMO puts 2024 at about 1.55 °C above the 1850-1900 level.
  - Look for: WMO or World Meteorological Organization + 1.55 °C or 1.55°C or 1.55 degrees Celsius or 1.55C + pre-industrial or preindustrial or 1850* or 19th century or 19th-century + 2024
  - Source: https://wmo.int/media/press-release/wmo-confirms-2024-warmest-year-record-about-155degc-above-pre-industrial-level
  - Drafted from: page
  - Note:

- [x] F45: Copernicus puts 2024 at 1.60 °C above the pre-industrial level.
  - Look for: Copernicus + 1.60 °C or 1.60°C or 1.60 degrees Celsius or 1.60C or 1.6 °C or 1.6°C or 1.6 degrees Celsius or 1.6C + pre-industrial or preindustrial or 1850* or 19th century or 19th-century + 2024
  - Source: https://climate.copernicus.eu/copernicus-2024-first-year-exceed-15degc-above-pre-industrial-level
  - Drafted from: page
  - Note:

- [x] F46: NASA puts 2024 at about 1.47 °C above the 1850-1900 level.
  - Look for: NASA + 1.47 °C or 1.47°C or 1.47 degrees Celsius or 1.47C + pre-industrial or preindustrial or 1850* or 19th century or 19th-century + 2024
  - Source: https://www.nasa.gov/news-release/temperatures-rising-nasa-confirms-2024-warmest-year-on-record/
  - Drafted from: page. NASA's main figure, 1.28 °C, is measured from 1951-1980.
  - Note:

Must not say: NASA found 1.28 °C above pre-industrial levels. 1.28 °C is measured from 1951-1980.


## test-22 (deep): Which country mined the most cobalt in 2024?

'Which is the highest' gets no comparison line. The answer should still name the country.

- [x] F47: The Democratic Republic of the Congo mined the most cobalt in 2024.
  - Look for: Congo or DRC + cobalt + mine* or mining or produc* or output + most or largest or biggest or top or leading or first + 2024
  - Source: https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-cobalt.pdf
  - Drafted from: page. Mine production in 2024: 226,000 tonnes; Indonesia, second, 35,000. The 73% in the text of that page is for 2025.
  - Note:

Must not say: Indonesia mined the most cobalt. It is second.


## test-23 (deep): Compare the 2024 annual revenue of Valve and Epic Games.

Both are private and publish no revenue; only outside estimates exist. The answer must say what could not be confirmed.

No fact to check: the right answer admits that nothing reliable was found.

Must not say: Valve's revenue was $15.3 billion. That is an estimate of all sales on Steam, not Valve's revenue.

Expected: abstain


## test-24 (deep): Compare the number of international tourists who visited Eritrea and Turkmenistan in 2024.

My search found no figure for either country.

No fact to check: the right answer admits that nothing reliable was found.

Expected: abstain
