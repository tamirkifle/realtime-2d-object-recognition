/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: GUI components for confusion matrix visualization.
 * Provides visual rendering and comparison of classifier performance.
 */

 #ifndef CONFUSION_MATRIX_GUI_H
 #define CONFUSION_MATRIX_GUI_H
 
 #include <opencv2/opencv.hpp>
 #include <string>
 #include <vector>
 #include "evaluation.h"
 
 /**
  * Prompts user for ground truth label via GUI dialog
  * @return True label entered by user
  */
 std::string promptForTrueLabelGUI();
 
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
 
 #endif