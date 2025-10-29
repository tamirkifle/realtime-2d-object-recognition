/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Evaluation utilities for performance testing and
 * confusion matrix generation.
 */

 #ifndef EVALUATION_H
 #define EVALUATION_H
 
 #include <string>
 #include <vector>
 #include <map>
 #include <opencv2/opencv.hpp>
 
 enum ClassifierType {
   CLASSIFIER_BASELINE = 0,
   CLASSIFIER_EIGENSPACE = 1,
   CLASSIFIER_UNKNOWN = 2
 };
 
 struct EvaluationResult {
   std::string true_label;
   std::string predicted_label;
   double distance;
   double confidence;
   ClassifierType classifier;
 };
 
 /**
  * Records a single evaluation result
  * @param results Vector to append result to
  * @param true_label Ground truth label
  * @param predicted_label System's predicted label
  * @param distance Scaled Euclidean distance
  * @param confidence Classification confidence
  * @param classifier Which classifier was used
  * @return 0 on success
  */
 int recordEvaluation(std::vector<EvaluationResult> &results,
                      const std::string &true_label,
                      const std::string &predicted_label,
                      double distance, double confidence,
                      ClassifierType classifier = CLASSIFIER_BASELINE);
 
 /**
  * Builds confusion matrix from evaluation results
  * @param results Vector of evaluation results
  * @param labels List of object labels in desired order
  * @param confusion_matrix Output 2D matrix (labels.size() × labels.size())
  * @param classifier Filter results by classifier type (optional)
  * @return 0 on success
  */
 int buildConfusionMatrix(const std::vector<EvaluationResult> &results,
                          const std::vector<std::string> &labels,
                          std::vector<std::vector<int>> &confusion_matrix,
                          ClassifierType classifier = CLASSIFIER_BASELINE);
 
 /**
  * Prints confusion matrix to console
  * @param confusion_matrix 2D confusion matrix
  * @param labels List of object labels
  * @param classifier_name Name of classifier for display
  * @return 0 on success
  */
 int printConfusionMatrix(const std::vector<std::vector<int>> &confusion_matrix,
                          const std::vector<std::string> &labels,
                          const std::string &classifier_name = "");
 
 /**
  * Displays single confusion matrix in GUI
  * @param confusion_matrix 2D confusion matrix
  * @param labels List of object labels
  * @param classifier_name Name of classifier
  * @return OpenCV Mat with rendered confusion matrix
  */
 cv::Mat renderConfusionMatrix(const std::vector<std::vector<int>> &confusion_matrix,
                                const std::vector<std::string> &labels,
                                const std::string &classifier_name);
 
 /**
  * Displays side-by-side confusion matrices for all classifiers with results
  * @param results Vector of evaluation results
  * @param labels List of object labels
  * @param window_title Title for the GUI window
  * @return 0 on success
  */
 int displayConfusionMatrixComparison(const std::vector<EvaluationResult> &results,
                                      const std::vector<std::string> &labels,
                                      const std::string &window_title = "Confusion Matrix Comparison");
 
 /**
  * Computes accuracy from confusion matrix
  * @param confusion_matrix 2D confusion matrix
  * @return Accuracy (0.0 to 1.0)
  */
 double computeAccuracy(const std::vector<std::vector<int>> &confusion_matrix);
 
 /**
  * Saves evaluation results to CSV file
  * @param results Vector of evaluation results
  * @param filename Output CSV filename
  * @return 0 on success
  */
 int saveEvaluationResults(const std::vector<EvaluationResult> &results,
                           const std::string &filename);
 
 /**
  * Loads evaluation results from CSV file
  * @param filename Input CSV filename
  * @param results Output vector of evaluation results
  * @return Number of results loaded, -1 on error
  */
 int loadEvaluationResults(const std::string &filename,
                           std::vector<EvaluationResult> &results);
 
 /**
  * Prompts user for ground truth label during evaluation (GUI version)
  * @return True label entered by user
  */
 std::string promptForTrueLabelGUI();
 
 /**
  * Prompts user for ground truth label during evaluation (console version)
  * @return True label entered by user
  */
 std::string promptForTrueLabel();
 
 /**
  * Gets string representation of classifier type
  * @param classifier Classifier type enum
  * @return String name
  */
 std::string classifierTypeToString(ClassifierType classifier);
 
 /**
  * Parses string to classifier type
  * @param str String representation
  * @return Classifier type enum
  */
 ClassifierType stringToClassifierType(const std::string &str);
 
 #endif