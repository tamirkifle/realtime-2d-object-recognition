/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Implementation of evaluation utilities for confusion
 * matrix generation and performance analysis.
 */

 #include "evaluation.h"
 #include "opencv2/opencv.hpp"
 #include <iostream>
 #include <fstream>
 #include <sstream>
 #include <iomanip>
 
 int recordEvaluation(std::vector<EvaluationResult> &results,
                      const std::string &true_label,
                      const std::string &predicted_label,
                      double distance, double confidence) {
   EvaluationResult er;
   er.true_label = true_label;
   er.predicted_label = predicted_label;
   er.distance = distance;
   er.confidence = confidence;
   results.push_back(er);
   return 0;
 }
 
 int buildConfusionMatrix(const std::vector<EvaluationResult> &results,
                          const std::vector<std::string> &labels,
                          std::vector<std::vector<int>> &confusion_matrix) {
   int n = labels.size();
   confusion_matrix.clear();
   confusion_matrix.resize(n, std::vector<int>(n, 0));
   
   std::map<std::string, int> label_to_index;
   for (size_t i = 0; i < labels.size(); i++) {
     label_to_index[labels[i]] = i;
   }
   
   for (const auto &result : results) {
     auto true_it = label_to_index.find(result.true_label);
     auto pred_it = label_to_index.find(result.predicted_label);
     
     if (true_it != label_to_index.end() && pred_it != label_to_index.end()) {
       int true_idx = true_it->second;
       int pred_idx = pred_it->second;
       confusion_matrix[true_idx][pred_idx]++;
     }
   }
   
   return 0;
 }
 
 int printConfusionMatrix(const std::vector<std::vector<int>> &confusion_matrix,
                          const std::vector<std::string> &labels) {
   int n = labels.size();
   
   std::cout << "\n========== CONFUSION MATRIX ==========" << std::endl;
   std::cout << "Rows = True Label, Columns = Predicted Label\n" << std::endl;
   
   std::cout << std::setw(12) << " ";
   for (const auto &label : labels) {
     std::cout << std::setw(12) << label;
   }
   std::cout << std::endl;
   
   std::cout << std::string(12 + 12 * n, '-') << std::endl;
   
   for (int i = 0; i < n; i++) {
     std::cout << std::setw(12) << labels[i];
     for (int j = 0; j < n; j++) {
       std::cout << std::setw(12) << confusion_matrix[i][j];
     }
     std::cout << std::endl;
   }
   
   std::cout << "\n======================================" << std::endl;
   
   double accuracy = computeAccuracy(confusion_matrix);
   std::cout << "Overall Accuracy: " << std::fixed << std::setprecision(2) 
             << (accuracy * 100.0) << "%" << std::endl;
   std::cout << "======================================\n" << std::endl;
   
   return 0;
 }
 
 double computeAccuracy(const std::vector<std::vector<int>> &confusion_matrix) {
   int correct = 0;
   int total = 0;
   
   for (size_t i = 0; i < confusion_matrix.size(); i++) {
     for (size_t j = 0; j < confusion_matrix[i].size(); j++) {
       total += confusion_matrix[i][j];
       if (i == j) {
         correct += confusion_matrix[i][j];
       }
     }
   }
   
   if (total == 0) return 0.0;
   return static_cast<double>(correct) / total;
 }
 
 int saveEvaluationResults(const std::vector<EvaluationResult> &results,
                           const std::string &filename) {
   std::ofstream file(filename);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not open file: " << filename << std::endl;
     return -1;
   }
   
   file << "true_label,predicted_label,distance,confidence" << std::endl;
   
   for (const auto &result : results) {
     file << result.true_label << ","
          << result.predicted_label << ","
          << std::fixed << std::setprecision(6)
          << result.distance << ","
          << result.confidence << std::endl;
   }
   
   file.close();
   std::cout << "Saved " << results.size() << " evaluation results to " 
             << filename << std::endl;
   return 0;
 }
 
 int loadEvaluationResults(const std::string &filename,
                           std::vector<EvaluationResult> &results) {
   results.clear();
   
   std::ifstream file(filename);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not open file: " << filename << std::endl;
     return -1;
   }
   
   std::string line;
   bool first_line = true;
   
   while (std::getline(file, line)) {
     if (first_line) {
       first_line = false;
       continue;
     }
     
     if (line.empty()) continue;
     
     std::stringstream ss(line);
     std::string token;
     EvaluationResult er;
     
     std::getline(ss, er.true_label, ',');
     std::getline(ss, er.predicted_label, ',');
     
     std::getline(ss, token, ',');
     er.distance = std::stod(token);
     
     std::getline(ss, token, ',');
     er.confidence = std::stod(token);
     
     results.push_back(er);
   }
   
   file.close();
   return results.size();
 }
 
 std::string promptForTrueLabelGUI() {
   std::string label = "";
   cv::Mat dialog(200, 500, CV_8UC3, cv::Scalar(50, 50, 50));
   
   cv::namedWindow("Enter True Label", cv::WINDOW_AUTOSIZE);
   
   while (true) {
     dialog.setTo(cv::Scalar(50, 50, 50));
     
     cv::putText(dialog, "EVALUATION MODE", cv::Point(140, 35),
                 cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 200, 100), 2);
     
     cv::putText(dialog, "Enter TRUE label for this object:", cv::Point(20, 75),
                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
     
     cv::rectangle(dialog, cv::Point(20, 90), cv::Point(480, 125),
                   cv::Scalar(70, 70, 70), -1);
     cv::rectangle(dialog, cv::Point(20, 90), cv::Point(480, 125),
                   cv::Scalar(150, 150, 150), 2);
     
     cv::putText(dialog, label, cv::Point(30, 112),
                 cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
     
     cv::putText(dialog, "Press ENTER to confirm, ESC to cancel", cv::Point(80, 160),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);
     
     cv::putText(dialog, "Type: Backspace to delete", cv::Point(120, 180),
                 cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(150, 150, 150), 1);
     
     cv::imshow("Enter True Label", dialog);
     
     char key = cv::waitKey(0);
     
     if (key == 27) {
       cv::destroyWindow("Enter True Label");
       return "";
     } else if (key == 13 || key == 10) {
       cv::destroyWindow("Enter True Label");
       return label;
     } else if (key == 8 || key == 127) {
       if (!label.empty()) {
         label.pop_back();
       }
     } else if (key >= 32 && key <= 126) {
       if (label.length() < 20) {
         label += key;
       }
     }
   }
 }
 
 std::string promptForTrueLabel() {
   std::string label;
   std::cout << "\n=== EVALUATION MODE ===" << std::endl;
   std::cout << "Enter TRUE label for this object: ";
   std::getline(std::cin, label);
   return label;
 }