# Rong Zhao | Research in quantitative marketing

My research asks when patterns in historical data remain useful for predicting subsequent behavior.
In two independent studies, I examine how customer segmentation criteria and the timing of available information affect the evaluation of predictive models.

## Sole-authored working papers

### [Selecting RFM Customer Segmentations: Historical Clustering Criteria and Prospective Outcome Validity](paper-summaries/customer-segmentation.md)

Do the segments that best describe past purchases also give the most accurate estimates of 90-day repurchase probabilities?
I held segment membership fixed and evaluated the estimates against later purchases.
In both retail datasets, all four historical criteria agreed on the number of segments at the final evaluation.
A finer segmentation gave more accurate estimates in each dataset.

### [Decision Time Information and the Validity of Response Models for Constrained Marketing](paper-summaries/response-models.md)

How well can a bank identify likely term deposit subscribers if it can call only one in five customers?
Call duration improves apparent accuracy, but the bank cannot know it before dialing.
I ranked contacts using customer attributes and prior campaign history.
The top fifth captured a smaller share of subscribers in the final block of the source file than in a random holdout.
The gap persisted when I matched the model fitting and calibration procedures.

## Earlier analyses

The code and notebooks cover the earlier analyses only. Each paper summary explains what the later study added.

- [Retail segmentation](project_1_retail_customer_segmentation/) describes four groups (K = 4) in UCI Online Retail. The paper evaluates subsequent purchases in Online Retail II and The Complete Journey.
- [Bank marketing](project_2_bank_campaign_optimization/) compares response models on a random holdout. The paper also tests how the ranking performs when the evaluation follows the order of the source records.
