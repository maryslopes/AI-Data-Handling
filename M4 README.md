# AI Data Handling Project M4 2026
Machine learning and AI projects 2026 course.

# My Project
Build an AI system that identifies early signs of equipment malfunction to reduce batch failures, prevent quality deviations, and support continuous improvement in pharmaceutical production environments.


##1. Inference Service Architecture and Implementation
The objective of Sprint 4 was to transform the Equipment Failure Prediction model developed during Sprint 3 into a functional inference service capable of generating predictions from equipment sensor measurements. The implementation also aimed to establish a foundation for scalability, model monitoring and continuous training.

In “M4_Lab 10_ Equipment Failure Model Serving”, I developed a REST API using FastAPI, Uvicorn and PyTorch. FastAPI was selected because it supports structured request validation, automatic API documentation and integration with Python-based machine learning models. Uvicorn provides the ASGI server required to handle HTTP requests, while PyTorch performs model inference.
The inference service follows a structured architecture in which incoming HTTP requests are validated, preprocessed and passed to the trained Neural Network. The model generates a prediction that is converted into a failure probability and returned to the requesting application as a JSON response.
The trained model and its preprocessing configuration are loaded once when the service starts. This avoids repeatedly loading model artifacts for individual requests and reduces unnecessary processing overhead.
The service uses a multilayer perceptron (MLP) with five input features, three hidden layers containing 100 neurons each, sigmoid activation functions and a final output logit. A sigmoid function converts the logit into a failure probability between zero and one.

The model uses five operational measurements:
1.	Air temperature (K).
2.	Process temperature (K).
3.	Rotational speed (rpm).
4.	Torque (Nm).
5.	Tool wear (min).
These features provide information about the equipment's operating conditions and are used to predict the binary target, Machine failure.

Inference API Implementation
The service exposes four endpoints:

Table API Implementation
Endpoint	Purpose
/health	Checks whether the model is loaded and ready.
/model	Returns model metadata and version information.
/predict	Predicts failure probability for one equipment record.
/predict/batch	Processes up to 100 equipment records in one request.

Each prediction returns a failure probability, predicted class, descriptive label, decision threshold and model version.
The decision threshold was set to 0.5. Probabilities at or above this threshold are classified as equipment failures.
Input validation is implemented using Pydantic. Invalid values, such as negative torque measurements, are rejected. Missing sensor values can be replaced using training-set medians.
The preprocessing pipeline also standardises numerical features using means and standard deviations calculated exclusively from training data. This ensures consistent transformations during training and inference and reduces the risk of data leakage.
The use of Pydantic ensures that incoming requests follow the expected input schema. Invalid requests return an HTTP 422 validation response rather than being passed directly to the model.
After validation, the preprocessing component converts the sensor measurements into a fixed feature order, applies any required imputation and standardisation, and generates the numerical input used by the Neural Network.
The model then performs inference without gradient calculations, reducing unnecessary computational overhead during prediction.
The trained model is packaged with three principal artifacts:
•	model.pt, containing the model weights.
•	preprocessing.json, containing preprocessing parameters.
•	metadata.json, containing model configuration, evaluation information and a SHA-256 checksum.
The checksum and model audit help detect incompatible or corrupted artifacts before the model is served.
The model-loading process verifies the expected architecture, input features, model parameter shapes and artifact integrity. It also checks for invalid model weights, such as NaN or infinite values. If these checks fail, the model is not made available for inference. 

Testing and Validation
“M4_Lab 10_ Equipment Failure Model Serving” notebook includes tests for single predictions, batch predictions, invalid inputs and repeatability.
The service was also configured to measure inference latency using 300 sequential requests, discarding the first 20 as warm-up requests.
This provides an initial performance baseline, although it does not represent performance under concurrent workloads.
The automated checks also verify that batch predictions are consistent with individual predictions and that requests exceeding the maximum batch size are rejected.
These tests help establish that the API follows its defined input and output contract before scalability testing is performed.
Technical decision: I selected a lightweight REST API rather than a more complex serving platform because the model is relatively small and the project focuses on demonstrating a reproducible machine learning system. This approach provides sufficient functionality for local testing while allowing future containerisation and cloud deployment.
A CPU-based inference service was considered appropriate because the model is relatively compact and individual predictions do not require the computational resources associated with large Neural Networks.
The architecture also separates model weights, preprocessing parameters and metadata, allowing model versions to be updated without changing the external API interface, provided the new model remains compatible with the serving implementation.

 <img width="945" height="447" alt="image" src="https://github.com/user-attachments/assets/7ed1ef07-15f5-4be0-aed8-3876a79ecec7" />


##2. Scalability and Performance of Inference
“M4_Lab 11_ Equipment Failure Load Testing and Scaling” investigated how the inference service behaves as the number of concurrent requests increases.
The objective was to measure latency, throughput and resource utilisation, identify performance limitations and select an appropriate scaling strategy.
I used Locust to simulate concurrent users making prediction requests to the Equipment Failure API.
The experiments considered:
1.	A single Uvicorn worker under increasing concurrent load.
2.	Two Uvicorn workers.
3.	Batch inference with different batch sizes.
4.	Server cold-start performance.
5.	Capacity planning against a defined service-level objective.
The load-testing configuration specified a target peak throughput of 2,000 requests per second, a p95 latency target of 50 milliseconds, and 30% capacity headroom.
These were planning targets rather than confirmed service capabilities.
The experiments were designed to determine whether the existing CPU-based service could accommodate increased demand and whether additional worker processes or batch processing offered practical performance benefits. 

Cold-Start Performance
Three cold-start measurements were performed to determine how long the server required to become ready.
The results previously obtained were:

Measurement	Time
Cold start 1	3.14 s
Cold start 2	3.24 s
Cold start 3	2.78 s
Average	3.05 s

The average cold-start time indicates that starting the service and loading the model introduces a delay of approximately three seconds.
This is important when considering autoscaling. If a service scales from zero instances, incoming requests may experience additional latency while a new instance starts.
For a production system, maintaining at least one warm instance could reduce this delay, although it would increase infrastructure costs.
The results demonstrate that startup latency is an important consideration when selecting a scaling strategy. Although scaling to zero can reduce infrastructure costs during periods of inactivity, it may introduce additional delays when the service receives its first request.
Concurrent Load Testing
The single-worker experiment tested 1, 2, 4, 8, 16, 32 and 64 concurrent users.
The two-worker experiment repeated the higher-load scenarios using 8, 16, 32 and 64 users.
Each main load test was configured to run for 15 seconds.
The experiments recorded requests per second, median latency, p95 latency, p99 latency, CPU utilisation, memory consumption and request failures.
Increasing concurrency can improve throughput until the server approaches its processing capacity. Beyond that point, requests may spend longer waiting, increasing response latency.
Using two workers can improve CPU utilisation by allowing multiple processes to handle requests. However, each worker loads its own model, increasing memory requirements.
The appropriate worker count therefore depends on the measured throughput improvement relative to the additional resource consumption.
The experiments used psutil to monitor CPU and memory consumption, allowing resource utilisation to be evaluated alongside request throughput and latency.
The p95 and p99 latency measurements are particularly important because they describe slower requests that may not be adequately represented by average latency.
The one-worker and two-worker results should be compared using the exported all_load_tests.csv file to identify the concurrency level at which throughput begins to plateau and latency increases. 
Batch Inference Performance
Batch processing produced particularly useful results.
The following measurements were obtained during the batching experiment.

Batch Inference Performance
Batch size	Requests/second	Predictions/second	Failures
1	158.9	158.9	0
10	148.5	1,484.6	0
50	116.4	5,819.7	0
100	97.7	9,765.5	0

Increasing batch size from 1 to 100 improved prediction throughput by approximately 61 times.
Although the number of HTTP requests processed per second decreased, the number of individual equipment predictions increased substantially.
This demonstrates that batching reduces the average overhead associated with processing each prediction.
All four configurations recorded zero request failures.
However, zero failures does not mean that latency requirements were necessarily satisfied. A system may successfully process every request while still responding too slowly.
The results demonstrate that batch processing is particularly beneficial when multiple equipment records can be evaluated together. By processing several observations within a single request, the service reduces repeated HTTP and application-processing overhead.
However, batching introduces a trade-off between total prediction throughput and response latency. Larger batches may require more time to complete, making them more suitable for scheduled or bulk analysis than for applications requiring immediate individual predictions.
Scaling Strategy and Technical Justification
Based on the experiments, I would favour a stateless inference service that supports horizontal scaling and batch processing.
The proposed architecture would use:
1.	Containerised API instances.
2.	Multiple worker processes where CPU resources permit.
3.	A load balancer distributing requests across instances.
4.	Autoscaling based on request volume and resource utilisation.
5.	Batch inference for workloads involving multiple equipment records.
Horizontal scaling is appropriate because each inference request can be processed independently. Additional instances can therefore increase capacity without requiring changes to the prediction logic.
Containerisation would allow the application, dependencies and model artifacts to be packaged into a consistent deployment environment. This would support reproducibility and simplify deployment across different computing environments.
A load balancer could distribute incoming requests across multiple API instances, while autoscaling could adjust the number of active instances according to demand.
Nevertheless, the tests were conducted in Google Colab, where computational resources are limited and the load generator shares resources with the server.
Consequently, the results should be considered experimental measurements rather than guaranteed production performance.
The short test duration and shared computing environment may influence the measured latency and throughput. Longer tests on dedicated infrastructure would be required to establish sustained production capacity.
Capacity-planning limitation: The notebook includes logic to calculate the number of instances required to meet the 2,000 requests/second target.
However, the actual capacity results must be confirmed from capacity_plan.csv before a specific instance count can be justified.
The capacity-planning calculation uses the highest measured throughput that satisfies the p95 latency requirement and records zero request failures. The calculation then reserves 30% capacity headroom before estimating the required number of service instances.
 
<img width="945" height="310" alt="image" src="https://github.com/user-attachments/assets/6aec1787-5ddb-4bcf-b7d4-77537deb4a32" />


The batching experiment demonstrates that increasing batch size significantly improves prediction throughput.
At batch size 1, the server achieved approximately 159 predictions per second, while batch size 100 achieved approximately 9,766 predictions per second.
This represents approximately a 61-fold improvement in throughput.
However, larger batches increased response latency.
All experiments recorded zero request failures, indicating that the server successfully handled the tested workloads.
These results support batch processing as an effective scalability improvement for the current application. Horizontal scaling and autoscaling remain proposed architectural improvements that would require further testing in a deployed environment.

##3. Continuous Training Pipeline
“M4_Lab 12_ Equipment Failure Continuous Training” extended the project by implementing a continuous training workflow.
The objective was to demonstrate how the Equipment Failure Prediction model could be updated when additional labelled equipment records become available.
In a real predictive maintenance system, new records could be collected from equipment monitoring systems and subsequently labelled using confirmed maintenance outcomes.
For this project, I simulated the arrival of additional labelled data using the existing development dataset.
This distinction is important: the records were not newly collected production observations. They were existing labelled records reused to demonstrate the retraining process.
The continuous training workflow was designed to validate incoming records, monitor data drift, trigger retraining, evaluate the updated model and register new model versions.
Data Preparation and Validation
The original training dataset was divided to reserve a separate validation subset for model promotion decisions.
The development dataset was then divided into two incoming batches.

Dataset	Records	Purpose
Base training data	6,400	Original model training
Batch A	500	First incoming data batch
Batch B	500	Second incoming data batch
Extended training data	7,400	Retraining the challenger


The original training partition contained 8,000 records. A separate 20% validation subset was reserved, leaving 6,400 records for the base model. The two incoming batches added 1,000 labelled observations to the retraining dataset.
This approach allows the effect of additional training data to be investigated while maintaining a separate validation dataset for model promotion decisions.
Each incoming batch passed through a validation function before being incorporated into training.
Validation included:
1.	Checking required columns.
2.	Confirming numerical sensor values.
3.	Verifying binary target labels.
4.	Detecting duplicate records.
5.	Checking for overlap with existing training, validation and test records.
The UDI column was used as the unique record identifier.
The initial validation of Batch A accepted all 500 records, with no rejected records. The recorded data manifest also contained 500 accepted records from Batch B.
The pipeline maintains a set of accepted identifiers to prevent the same records from being added repeatedly.
During subsequent notebook execution, previously accepted records were correctly rejected as duplicates. This demonstrated the importance of maintaining consistent pipeline state when rerunning notebook cells.
Records that fail validation can be placed in a quarantine directory rather than being incorporated into training. This reduces the risk of introducing invalid or duplicate observations into the retraining dataset.
The pipeline also records dataset fingerprints and source information in a data manifest, providing traceability between accepted data batches and model versions. 
Data Drift Detection
The pipeline uses the Population Stability Index (PSI) to compare the distribution of incoming sensor measurements with the original training data.
A PSI threshold of 0.20 was configured to identify notable distribution changes.
Drift monitoring is important because equipment operating conditions may change due to maintenance, component wear, changes in operating environments or sensor calibration.
However, distribution drift does not necessarily indicate that the model has become less accurate.
The PSI calculation compares the distributions of individual features between the reference training dataset and incoming observations. Values exceeding the configured threshold indicate that the feature distribution has changed sufficiently to warrant further investigation.
Drift monitoring is therefore used as an indicator for potential retraining rather than direct evidence of reduced model accuracy.
Retraining Trigger
The pipeline supports retraining based on the accumulation of additional labelled records or notable feature drift.
For the demonstration, retraining was triggered after the two development-data batches had been incorporated.
The challenger was then trained on the extended dataset.
The retraining logic checks whether the number of accepted records reaches the configured threshold. It also considers whether notable feature drift has occurred, provided sufficient additional observations are available.
The workflow combines automated data validation, preprocessing, training, evaluation and model registration with a human-controlled promotion decision.
This provides a practical balance between repeatability and operational safety.
The retraining pipeline refits preprocessing using the extended training dataset and packages the resulting transformations with the updated model. This ensures that the challenger uses preprocessing parameters appropriate to the data on which it was trained.

##4. Evaluation of a Retrained Model
Evaluation Methodology
The original model (v1) and retrained challenger (v2) were evaluated using the same frozen test dataset to ensure a fair and consistent comparison of predictive performance.
The notebook generates a SHA-256 fingerprint to verify that the test dataset remains unchanged throughout the continuous training experiment.
The comparison uses the following evaluation metrics:
Accuracy: Measures the proportion of correctly classified observations.
Precision: Measures the proportion of predicted equipment failures that correspond to actual failures.
Recall: Measures the proportion of actual equipment failures correctly identified.
F1-score: Provides a combined measure of precision and recall.
ROC-AUC: Evaluates the model's ability to distinguish between failure and non-failure observations across classification thresholds.
Confusion matrices: Identify true positives, true negatives, false positives and false negatives.
These metrics provide complementary perspectives on model performance, particularly because the dataset contains substantially fewer failure observations than non-failure observations.
For equipment failure prediction, recall is particularly important because false negatives represent actual equipment failures that remain undetected. Such errors could result in missed maintenance opportunities, unexpected downtime and operational disruption.
Precision is also important because false-positive predictions may result in unnecessary maintenance inspections and additional operational costs.
Therefore, the evaluation considers the trade-off between detecting genuine failures and minimising unnecessary maintenance alerts.

The results obtained from the original and retrained models are presented in Figure below.
 
<img width="945" height="576" alt="image" src="https://github.com/user-attachments/assets/c54cd266-1b43-4415-b93b-bc052a0bcc1d" />



The development results indicate that the retrained model achieved slightly better performance across all reported metrics.
Accuracy increased from 97.7% to 97.9%, while precision improved from 0.718 to 0.744.
Recall increased from 0.519 to 0.593, and the F1-score improved from 0.602 to 0.660.
ROC-AUC also increased slightly from 0.965 to 0.967.
These findings suggest that incorporating additional labelled observations improved the model's performance on the development dataset, particularly its ability to identify equipment failures.
However, improvements on the development dataset do not necessarily translate into improved performance on unseen test observations.
Frozen Test Dataset Performance
The frozen test dataset provides a more reliable basis for comparing the generalisation performance of the two models.
The original model (v1) achieved slightly better overall classification performance than the retrained model (v2).
Accuracy decreased from 98.1% to 97.9% following retraining.
Precision decreased from 0.714 to 0.686, while recall decreased from 0.735 to 0.706.
The F1-score also decreased from 0.725 to 0.696.
The reduction in recall is particularly important for predictive maintenance because it indicates that the retrained model identified a smaller proportion of actual equipment failures.
However, ROC-AUC increased marginally from 0.983 to 0.984.
This suggests that the retrained model retained a similar ability to distinguish between failure and non-failure observations across classification thresholds, despite performing slightly worse at the selected classification threshold of 0.5.
Overall, the results indicate that additional training data did not produce a consistent improvement in performance on unseen observations.

##5. Model Deployment, Lifecycle Management and Technical Decisions
The final stage of Sprint 4 focused on managing model versions and demonstrating how an updated model could be introduced into the inference service.
MLflow was selected to manage the model lifecycle because it supports experiment tracking, model registration, artifact storage and version aliases.
The implementation uses three important aliases:
•	Champion: The model currently selected for serving.
•	Challenger: A newly trained model being evaluated.
•	Previous: The model version retained for rollback.
The registry also stores model lineage information, allowing each version to be associated with its training dataset, evaluation metrics and promotion status.
Model Promotion
Before a challenger can replace the champion, it must pass a promotion gate.
The implemented checks include:
1.	Successful model loading.
2.	Consistency between notebook and API predictions.
3.	Development accuracy within the configured tolerance.
4.	Development ROC-AUC within the configured tolerance.
5.	Acceptable inference latency.
The accuracy and ROC-AUC tolerance was configured at 0.02, allowing a challenger to perform no more than two percentage points below the champion on these measures.
The latency gate requires the challenger p95 latency to remain within 1.5 times the champion's measured latency.
Automatic promotion was disabled through AUTO_PROMOTE = False, keeping the final decision under human control.
This is appropriate because deploying a poorly performing equipment failure model could lead to missed maintenance requirements or unnecessary interventions.
The promotion gate therefore considers both predictive performance and operational compatibility before allowing a new model version to replace the existing service.
However, the current gate does not explicitly require the challenger to maintain or improve failure-class recall. Adding a minimum recall requirement would provide an additional safeguard against promoting a model that misses more equipment failures despite maintaining acceptable overall accuracy.
Blue-Green Deployment
The deployment demonstration uses two service instances:
•	Blue deployment on port 8000.
•	Green deployment on port 8001.
Both instances receive comparable equipment prediction requests before the selected model is promoted.
This approach allows the challenger to be tested without immediately replacing the existing service.
The blue-green deployment approach enables the original and challenger models to be evaluated side by side. Differences in predictions, response latency and request failures can be examined before the final deployment decision.
The demonstration uses separate local Uvicorn processes rather than a production load balancer. It therefore demonstrates the principle of controlled deployment without requiring expensive cloud infrastructure.
Rollback Strategy
The lifecycle implementation also includes a rollback drill.
If a newly deployed model performs poorly, the previous model can be restored by updating the MLflow registry aliases and restarting the inference service with the earlier model bundle.
This avoids retraining the previous model and provides a repeatable recovery procedure.
The implementation records promotion and rollback operations in a log, supporting traceability and auditability.
The rollback process allows a previously validated model version to be restored without repeating the training process. This reduces recovery complexity and supports continuity if a newly deployed model performs poorly.
The workflow also restores the selected champion configuration after the rollback demonstration, preventing the drill from permanently changing the intended model version.
Technical Limitations and Future Improvements
Although the lifecycle workflow demonstrates the main MLOps principles, several limitations remain.
First, the incoming training data was simulated using previously held-out development records rather than genuinely new equipment observations.
Second, the implementation runs in a temporary notebook environment rather than a persistent production platform.
Third, promotion is based on offline evaluation and limited serving checks.
A production deployment would require continuous monitoring of inference latency, request failures, sensor drift and confirmed equipment failure outcomes.
An additional technical limitation is that the original inference service and continuous training implementation use different Neural Network architectures and preprocessing formats.

##6.Conclusion
Sprint 4 extended the Equipment Failure Prediction project beyond model training by introducing an inference API, practical performance testing and a continuous training workflow.
The main findings were that the model could be exposed through a structured REST interface, batching substantially increased prediction throughput, and additional labelled records could be incorporated into a version-controlled retraining process.
The experiments also highlighted important engineering considerations, including cold-start delays, the relationship between throughput and latency, duplicate-data protection, model compatibility and the importance of maintaining a frozen test dataset.
The continuous training workflow further demonstrated how model versions can be registered, evaluated, promoted and restored using MLflow. This provides a practical foundation for managing model updates while maintaining traceability and operational control.
Overall, the work provides a foundation for a maintainable machine learning service.
Further development would be required before production deployment, particularly in relation to monitoring, reliability, model compatibility and validation using genuinely new equipment data.









