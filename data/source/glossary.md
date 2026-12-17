# Glossary source

Plain-English explanations of wireless terms, one entry per term. `scripts/build_dataset.py` reads this file and writes each entry into `data/processed/rag_chunks.jsonl` as a chunk with `type: "glossary"`.

Carrier-specific details were checked against carrier pages on 2026-12-17 (most come from the same pages as `data/raw/plans.csv`). Edit the wording freely; keep carrier detail tied to the carrier it belongs to.

## Format

Each entry starts with a `## ` heading (the term), then `key: value` lines, a blank line, and the body text up to the next `## ` heading.

- `id`: stable chunk id suffix (lowercase, hyphens). Changing it creates a new chunk id.
- `also_called`: other words customers use, comma-separated. Added to the chunk text to help retrieval.
- `carrier` / `network`: `All` for general terms, or the one carrier the term belongs to.
- `sources`: pages the carrier-specific facts came from, separated by ` ; `. The first one becomes the chunk's `source_url`.

Everything above the first entry heading is ignored by the build.

<!-- entries -->

## Premium data
id: premium-data
also_called: priority data, high-speed data that can't slow down, premium network data
carrier: All
network: All
sources: https://www.t-mobile.com/cell-phone-plans ; https://att.com/unlimited ; https://www.verizon.com/plans/unlimited/myplan ; https://www.usmobile.com/get-started-unlimited?plan=10+GB+Plan

Premium data is data that keeps full priority on the network, so it isn't slowed down when a cell site gets busy. Carriers word it differently: T-Mobile and Verizon say "premium data", AT&T says high-speed data that "can't slow down based on usage", and US Mobile says "priority data". Some plans give unlimited premium data, such as Verizon Unlimited Ultimate, T-Mobile T-Mix More and Loaded, and AT&T Unlimited Premium 2.0 and Elite 2.0. Others give a monthly allowance, such as 50 GB on T-Mobile T-Mix Standard and Saver or 100 GB per line on AT&T Unlimited Extra 2.0. When the allowance runs out, data on an unlimited plan keeps working but can be deprioritized (see Deprioritization). Premium data is a separate thing from hotspot data and from 5G access, which each plan lists on their own.

## Deprioritization
id: deprioritization
also_called: network management, data prioritization, may slow when busy, congestion management
carrier: All
network: All
sources: https://www.t-mobile.com/responsibility/consumer-info/policies/internet-service ; https://about.att.com/sites/broadband/network

Deprioritization means your data waits behind other customers' data on the same cell site, but only while that site is congested. When the site isn't busy you won't notice anything; when it is, pages and video can load more slowly than for someone on a higher-priority plan. It is different from throttling, which caps your speed all the time once you pass a limit. Who gets deprioritized depends on the plan: plans without premium data, plans that have used up their premium allowance, and many prepaid and MVNO plans sit lower in line. T-Mobile says it prioritizes data by plan and brand, and AT&T says customers under its congestion management may see slower speeds than others on the same cell site. Using Wi-Fi isn't affected.

## AutoPay discount
id: autopay
also_called: auto pay, autopay credit, paperless billing discount, automatic payments
carrier: All
network: All
sources: https://www.verizon.com/plans/unlimited/myplan ; https://www.verizon.com/support/verizon-simplicity-faqs/ ; https://att.com/unlimited ; https://www.t-mobile.com/cell-phone-plans ; https://www.cricketwireless.com/cell-phone-plans/all-plans ; https://www.metrobyt-mobile.com/phone-plans

An AutoPay discount is money off your monthly bill for letting the carrier charge you automatically, usually together with paperless billing. Most advertised prices already assume it, so without AutoPay you pay more. As of 17 Dec 2026: Verizon takes $10 a line off with Auto Pay and paper-free billing, and its Simplicity Plan needs a checking or savings account or a Verizon card for it. AT&T takes up to $10 a line off: the full $10 with a bank account or its Points Plus Citi card, $5 with a debit card, and nothing with other credit cards, and it can take 2 to 3 bills to start. T-Mobile's T-Mix prices are $10 a line lower with AutoPay. Cricket takes $5 a month off (one credit per account) and Metro by T-Mobile $5 on one line. Visible has flat prices with no AutoPay discount. This dataset shows prices with and without AutoPay so you can compare.

## BYOD (bring your own device)
id: byod
also_called: bring your own phone, BYOP, keep your phone, switch with my phone
carrier: All
network: All
sources: https://att.com/unlimited

BYOD means bring your own device: you keep a phone you already own and move it to a new plan or carrier instead of buying or financing a new one. It is usually the cheapest way to switch. The phone has to work on the new carrier's network, and if it is locked to your current carrier it has to be unlocked first; each carrier sets its own unlock rules. Some carriers reward it: AT&T's Unlimited prices listed on 17 Dec 2026 already include a $5 a line credit for bringing your own phone, for up to 36 months. The trade-off is that BYOD usually means skipping the free-phone and trade-in deals that come with buying a phone on a new line.

## MVNO
id: mvno
also_called: mobile virtual network operator, discount carrier, budget carrier, prepaid brand
carrier: All
network: All
sources: https://www.visible.com/plans ; https://www.mintmobile.com/plans/ ; https://www.usmobile.com/get-started-unlimited?plan=10+GB+Plan

An MVNO (mobile virtual network operator) is a phone company that doesn't own cell towers and instead runs on one of the three big networks: Verizon, AT&T or T-Mobile. You get the host network's coverage, usually for less money, but your data often has lower priority when a site is busy and the perks are thinner. Some of the best-known low-cost brands are owned by the big carriers themselves: Visible by Verizon, Cricket by AT&T, and Metro by T-Mobile and Mint Mobile by T-Mobile. In this dataset, Visible runs on Verizon, Mint on T-Mobile, and US Mobile can use more than one network. Visible, Mint and US Mobile are marked brand_type "Prepaid MVNO"; the carriers' own prepaid brands (Verizon Prepaid, AT&T Prepaid, Cricket, Metro) are marked "Prepaid".

## 5G Ultra Wideband (Verizon)
id: 5g-ultra-wideband
also_called: 5G UW, 5G UWB, Ultra Wideband, Verizon fast 5G
carrier: Verizon
network: Verizon
sources: https://www.verizon.com/products-perks/perks/5g-ultra-wideband ; https://www.verizon.com/plans/unlimited/myplan ; https://www.verizon.com/about/news/verizon-prepaid-unlimited-value-plan-refreshed-lineup ; https://www.visible.com/plans

5G Ultra Wideband (5G UW) is Verizon's name for its fastest 5G, which uses mid-band and high-band airwaves. Verizon says it is about twice as fast as its regular 5G, which it calls 5G Nationwide and describes as similar to 4G LTE speeds. To use it you need a 5G Ultra Wideband-capable phone and you need to be inside a 5G UW coverage area; a 4G phone can't use it. As of 17 Dec 2026 it is included on myPlan Unlimited Ultimate and Unlimited Plus, the Simplicity Plan, Verizon Prepaid Unlimited and Unlimited Plus, and Visible+ and Visible+ Pro. Unlimited Welcome doesn't include it, but Verizon offers it as a $5 a month add-on. The name is Verizon's own; AT&T and T-Mobile use different names for their faster 5G.

## Hotspot throttling
id: hotspot-throttling
also_called: mobile hotspot, tethering, hotspot data, hotspot cap, hotspot speed
carrier: All
network: All
sources: https://att.com/unlimited ; https://www.verizon.com/plans/unlimited/myplan ; https://www.t-mobile.com/cell-phone-plans ; https://www.t-mobile.com/responsibility/consumer-info/policies/internet-service ; https://www.visible.com/plans

Mobile hotspot (also called tethering) lets your phone share its data with a laptop, tablet or another device. Most plans include a set amount of high-speed hotspot data each month. After you use it, hotspot keeps working but its speed is capped low until the next bill cycle; that cap is hotspot throttling. Examples as of 17 Dec 2026: AT&T Unlimited Premium 2.0 gives 100 GB a line, then 128 Kbps. Verizon Unlimited Plus gives 30 GB, then 3 Mbps on 5G Ultra Wideband or 600 Kbps on 5G/4G LTE, and Unlimited Ultimate slows to 6 Mbps after 200 GB. T-Mobile T-Mix Loaded gives 250 GB, and T-Mobile's network policy says hotspot drops to 600 Kbps after the high-speed amount. Some plans cap hotspot speed from the start instead, like Visible at 5, 10 or 15 Mbps depending on the plan. At 128 to 600 Kbps hotspot is only good for email and messaging; a few Mbps is enough for browsing and standard-definition video.

## Picks (T-Mobile T-Mix)
id: picks
also_called: T-Mix Picks, T-Mobile perks, choose your perks, Netflix on T-Mobile
carrier: T-Mobile
network: T-Mobile
sources: https://www.t-mobile.com/news/un-carrier/t-mobile-introduces-tmix ; https://www.t-mobile.com/cell-phone-plans

Picks are how T-Mobile's T-Mix plans, announced in October 2026, let you choose your own perks. Each plan comes with a number of Picks that grows with the tier and the number of lines. As of 17 Dec 2026: T-Mix Standard has 1 Pick at 1 line and 3 at 3 lines, More has 2 and 6, Loaded has 3 and 9, and Saver showed none. You spend one Pick on one benefit: a partner service such as Netflix, Hulu, Apple TV, ESPN Unlimited, YouTube Premium or DashPass, or a wireless benefit such as T-Satellite, Optimized Video Calls or a phone promotion. Partner Picks can be changed four times a year, wireless benefits like T-Satellite at any time, and a Pick used for a phone promotion stays tied up for the length of that promotion. Picks have no cash value, and unused Picks don't carry over to the next quarter.

## Verizon plan perks (myPlan)
id: verizon-plan-perks
also_called: myPlan perks, Verizon perks, Verizon add-ons, Disney bundle on Verizon, Netflix on Verizon
carrier: Verizon
network: Verizon
sources: https://espanol.verizon.com/support/plan-perks/ ; https://www.verizon.com/plans/unlimited/myplan

Verizon's myPlan works by picking a base Unlimited plan (Welcome, Plus or Ultimate) and then adding perks one at a time, each with its own monthly price, instead of paying for a bundle of extras. As listed on 17 Dec 2026, most perks are $10 a month, including the Disney+, Hulu and ESPN+ bundle (with ads), Apple One, Apple Music Family, Second Number, TravelPass days and Verizon Family Plus; the Netflix and HBO Max (with ads) bundle is $13. Perks are added or removed in the My Verizon app. Unlimited Ultimate includes Verizon Family Plus and Identity Secure, with a bill credit that offsets their cost. The Simplicity Plan also offers perks from $10 a month. Perk prices are not included in this dataset's plan prices, so add them on top.

## Postpaid vs prepaid
id: postpaid-vs-prepaid
also_called: prepaid plan, postpaid plan, pay as you go, monthly plan, contract
carrier: All
network: All
sources: data/raw/plans.csv ; notebooks/01_explore.ipynb

Postpaid means you are billed after each month of service, usually after a credit check, and it is where carriers offer monthly phone financing and their biggest perks and phone deals. Prepaid means you pay before each month starts, with no credit check; you usually buy the phone outright or bring your own. Prepaid plans are often cheaper, especially for one line, and more of them include taxes and fees in the price. The big carriers sell both, for example Verizon and Verizon Prepaid, or AT&T and AT&T Prepaid, and none of the big three postpaid plans in this dataset needs an annual contract. On 17 Dec 2026 the median one-line price in this dataset was $72.50 for postpaid, $45 for carrier-brand prepaid and $25 for prepaid MVNOs, but postpaid drops to a median of $45 a line on a four-line account.

## Taxes and fees
id: taxes-and-fees
also_called: regulatory fee, recovery fee, activation fee, surcharges, why is my bill higher, out the door price
carrier: All
network: All
sources: https://www.t-mobile.com/cell-phone-plans ; https://att.com/unlimited ; https://www.verizon.com/plans/unlimited/myplan ; https://www.visible.com/plans ; https://www.metrobyt-mobile.com/phone-plans ; https://www.usmobile.com/get-started-unlimited?plan=10+GB+Plan

The advertised plan price often isn't what lands on the bill. The big three postpaid carriers add taxes plus monthly fees of their own on top. As of 17 Dec 2026, T-Mobile's Regulatory Programs & Telco Recovery Fee is $5.49 per voice line, AT&T's Administrative/Regulatory Cost Recovery Fee is up to $4.99 per line, and Verizon adds taxes, government fees and surcharges. There can be one-time charges too: an activation or upgrade fee of up to $40 at Verizon or up to $50 at AT&T, and a device connection charge of up to $35 a line at T-Mobile. Some prepaid brands and MVNOs, such as Visible, US Mobile and Metro by T-Mobile, include taxes and fees in the price. The taxes_fees_included field in this dataset says which is which.

## Multi-line pricing
id: multi-line-pricing
also_called: price per line, family plan, adding a line, line count discount, how much for 4 lines
carrier: All
network: All
sources: https://www.verizon.com/plans/unlimited/myplan ; https://www.verizon.com/support/verizon-simplicity-faqs/ ; https://att.com/unlimited ; https://www.t-mobile.com/cell-phone-plans

Most postpaid plans charge less per line the more lines are on the account, so a family plan's "price per line" depends on how many lines you have. Carriers show it as a per-line price or as a monthly total, and both usually assume AutoPay. In this dataset, a line on a four-line account costs 36% to 54% less than a single line on every big-three postpaid plan except Verizon Simplicity, which its FAQ lists at a flat $45 a line with AutoPay. Verizon myPlan also gives an account credit of $10 a month at 3 lines and $20 at 4 or more with Auto Pay. AT&T prices plans by the total number of lines on the account, even when lines are on different plans. Prepaid and MVNO multi-line discounts are usually smaller and vary by brand.
