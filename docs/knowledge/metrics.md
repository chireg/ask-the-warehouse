# Metric definitions

Standard definitions for business metrics on the Olist warehouse. When a question uses
one of these terms, compute it exactly as defined here and say which definition was used.
Unless a question says otherwise, exclude orders with status `canceled` or `unavailable`.

## GMV (gross merchandise value)

Total value of items sold, excluding freight: `sum(order_items.price)`.

```sql
SELECT sum(oi.price) AS gmv
FROM order_items oi
JOIN orders o USING (order_id)
WHERE o.order_status NOT IN ('canceled', 'unavailable');
```

Use `order_purchase_timestamp` to place GMV in time. Revenue including freight is a
different metric (see total revenue).

## Total revenue

What customers paid, including freight: `sum(order_items.price + order_items.freight_value)`.
`sum(order_payments.payment_value)` gives nearly the same figure; small differences come
from vouchers and rounding. Prefer the order_items version so revenue can be split by
product, category or seller.

## Number of orders

`count(DISTINCT orders.order_id)`, excluding canceled and unavailable orders unless the
question asks about all orders.

## AOV (average order value)

GMV divided by the number of orders, over the same set of orders. Compute per order
first, then average:

```sql
WITH per_order AS (
    SELECT oi.order_id, sum(oi.price) AS order_value
    FROM order_items oi
    JOIN orders o USING (order_id)
    WHERE o.order_status NOT IN ('canceled', 'unavailable')
    GROUP BY oi.order_id
)
SELECT avg(order_value) AS aov FROM per_order;
```

## Number of customers

`count(DISTINCT customers.customer_unique_id)`. Do not count `customer_id`: it is
different for every order, so it counts orders, not people.

## Repeat customer rate

Share of customers (by `customer_unique_id`) with two or more orders. It is low in this
dataset, around 3%.

## Delivery time

Days from purchase to delivery, for delivered orders only:
`date_diff('day', order_purchase_timestamp, order_delivered_customer_date)`.
Report the median as well as the average; a few very slow deliveries pull the average up.

## Late delivery rate

Share of delivered orders that arrived after the promised date:
`order_delivered_customer_date > order_estimated_delivery_date`, out of orders with
status `delivered` and a non-null `order_delivered_customer_date`. Compare dates, not
timestamps: `CAST(order_delivered_customer_date AS DATE) > CAST(order_estimated_delivery_date AS DATE)`.

## Average review score

`avg(order_reviews.review_score)` on the 1 to 5 scale. When grouping by product, category
or seller, join reviews to order_items through `order_id`. An order with several items
then counts its review once per item, so say so in the answer.

## Negative and positive reviews

Negative review: `review_score` of 1 or 2. Positive review: 4 or 5. A score of 3 is neutral.
The share of negative reviews is a common satisfaction measure alongside the average score.

## Freight ratio

Freight as a share of item price: `sum(freight_value) / sum(price)`. High values point to
heavy or bulky categories, or long shipping distances.

## Installments

Average number of installments, from `order_payments.payment_installments`, usually
reported for `payment_type = 'credit_card'` only, since other methods are paid at once.
