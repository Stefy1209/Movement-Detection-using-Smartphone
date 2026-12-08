# Speaker notes (target 5:30, limit 6:00)

About 700 words at a calm pace of 130 words per minute. The time in brackets is the cumulative time at the end of each slide.

## 1. Title (0:15)

Good morning. My report is about recognising human activities from smartphone sensors with linear support vector machines, and about explaining what these models base their decisions on.

## 2. Problem and goals (1:00)

Every smartphone has an accelerometer and a gyroscope, so the phone itself can tell whether its owner is walking, climbing stairs, sitting, standing or lying. This is useful for assisted living, fall alarms, rehabilitation or fitness tracking, and since it runs on the phone, the model must be both accurate and cheap.

The standard benchmark is UCI HAR: thirty volunteers with a phone on the waist, and 561 engineered features for every window of 2.56 seconds. The test set contains nine subjects that are never seen in training.

I had three goals: review the literature, compare a linear SVM trained with Pegasos, which I implemented from scratch, with LinearSVC from scikit-learn, and explain the predictions with SHAP.

## 3. Literature (1:45)

The authors of the data set used a Gaussian kernel SVM and reached 96 percent. Later works combine the SVM with feature selection and report about 98 percent, while convolutional and recurrent networks on the raw signals stay between 93 and 96 percent. So on this data the SVM is at least as good as deep learning. Two things are common to all these works: they all confuse sitting with standing, and none of them explains its individual predictions.

## 4. Method (2:45)

Both models are one-vs-rest: one hyperplane per activity, and a window goes to the activity with the highest score. Pegasos minimises the regularised hinge loss with stochastic sub-gradient steps: at each step it draws one window and, if that window is inside the margin, moves the weights towards it. My implementation has no bias term.

C and the number of iterations are chosen by stratified 10-fold cross-validation on the macro F-measure, and I report confidence intervals. The metrics are computed per class and also per hyperplane.

For explanations I use SHAP. For a linear model it has an exact closed form: the contribution of a feature is its weight times its distance from the training mean. To check that the explanations are faithful, I remove the most important features and see how fast accuracy drops.

## 5. Results (3:45)

On the test subjects, Pegasos reaches 96.2 percent accuracy and LinearSVC 96.7, a difference of only 14 windows. Both match the kernel baseline, so the features make the classes almost linearly separable.

Cross-validation is about two points higher, because the folds mix windows of the same people. That gap is the cost of generalising to a new person.

The confusion matrix shows the main error: 58 sitting windows predicted as standing. The original paper had 57, so this error does not depend on the classifier.

## 6. What do the models rely on? (4:30)

The SHAP values reproduce every score exactly, up to rounding. Aggregated by sensor signal, the most important ones are the gravity component, which describes the orientation of the phone, and the entropy of the jerk signals, which describes how irregular the movement is. Lying is recognised from gravity along the X axis, which is exactly what physics predicts. The two models, trained with different losses and solvers, agree closely, with a rank correlation of 0.92.

## 7. Sitting vs. standing and faithfulness (5:15)

For the misclassified sitting windows, gravity along the Y axis pushes the score towards standing. When someone sits upright, a phone on the waist sees almost the same orientation as when standing, so a better classifier cannot fix this; we need another sensor position or temporal context.

The deletion test shows the explanations are faithful: removing only the top feature drops accuracy from 96 to 90 percent, and ten features drop it to 58, while ten random features change almost nothing.

## 8. Conclusions (5:45)

To conclude: a linear SVM written from scratch is as accurate as the library and the kernel baseline, sitting versus standing remains the main error, and SHAP gives exact and faithful explanations. As further work, I would use cross-validation grouped by subject, add a bias term to Pegasos, and test on real-life data. Thank you.

## If time runs short

Drop the second paragraph of slide 5 (cross-validation gap) and the last sentence of slide 6 (model agreement); both can come back in the questions.
