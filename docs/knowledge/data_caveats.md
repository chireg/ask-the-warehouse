# Data caveats

Known gaps and quirks in the Olist data. Mention the relevant caveat when it could change
the reading of an answer.

## Date coverage

Orders run from 4 September 2016 to 17 October 2018, but only January 2017 to August 2018
is complete. 2016 has a few hundred orders (none in November), and September and October
2018 have only 20 orders between them. Trends and month-over-month comparisons should use
January 2017 to August 2018. Year-over-year comparisons are only possible for January to
August (2017 versus 2018).

## Black Friday spike

November 2017 has about 7,500 orders, far above the months around it, because of Black
Friday (24 November 2017). Treat it as a seasonal spike, not a trend change.

## Reviews are in Portuguese

Review titles and messages are written in Portuguese by customers, often informally and
with typos. Most reviews (57%) have no text at all, only a score. Reviews with text skew
toward strong opinions, so they are not a representative sample of all customers.
Quote review text in the original Portuguese and add an English translation.

## Customer identity

`customer_id` changes with every order. Only `customer_unique_id` identifies a person.
Most customers ordered once, so cohort and retention figures are small.

## Delivered orders without a delivery date

8 orders have status `delivered` but no `order_delivered_customer_date`. Delivery time
and late delivery metrics exclude them.

## Missing product data

610 products have no category, and their dimensions are often missing too. Category
breakdowns show them as null; label them "unknown category" rather than dropping them
silently.

## Product listings have no text

The dataset has no product names or descriptions, only their lengths in characters.
Questions about specific product names cannot be answered; products are identified by
`product_id` and category only.

## Anonymised identifiers

All ids are hashes. Seller and customer names are not in the data. Locations are given
only as zip code prefix, city and state.
