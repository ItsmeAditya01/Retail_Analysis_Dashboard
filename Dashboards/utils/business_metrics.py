import pandas as pd


def calculate_churn_rate(df,days=90):

    latest=df["invoice_date"].max()

    customer_last=(
        df.groupby("customer_id")
        ["invoice_date"]
        .max()
    )

    churned=(
        latest-customer_last
    ).dt.days>days

    churn_rate=(
        churned.sum()
        /
        len(customer_last)
    )*100

    return round(churn_rate,2)


def repeat_customer_rate(df):

    repeat=(
        df.groupby(
            "customer_id"
        )["invoice_no"]
        .nunique()
    )

    repeat_count=(repeat>1).sum()

    rate=(
        repeat_count
        /
        len(repeat)
    )*100

    return round(rate,2)


def average_order_value(df):

    revenue=(
        df["quantity"]
        *
        df["unit_price"]
    ).sum()

    orders=(
        df["invoice_no"]
        .nunique()
    )

    return round(
        revenue/orders,
        2
    )


def frequent_customers(df,n=10):

    temp=df.copy()

    temp["Revenue"]=(
        temp["quantity"]
        *
        temp["unit_price"]
    )

    result=(
        temp.groupby(
            "customer_id"
        )
        .agg(
            Orders=(
                "invoice_no",
                "nunique"
            ),
            Revenue=(
                "Revenue",
                "sum"
            )
        )
        .sort_values(
            "Orders",
            ascending=False
        )
        .head(n)
        .reset_index()
    )

    return result
    