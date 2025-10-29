/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Implementation of object database functions for storing
 * and retrieving labeled feature vectors in CSV format.
 */

 #include "database.h"
 #include <fstream>
 #include <sstream>
 #include <iostream>
 #include <iomanip>
 
 int writeFeatureToDatabase(const std::string &filename, const std::string &label,
                            const FeatureVector &features) {
   std::ofstream file(filename, std::ios::app);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not open database file: " << filename << std::endl;
     return -1;
   }
   
   file << label << ","
        << std::fixed << std::setprecision(6)
        << features.percent_filled << ","
        << features.aspect_ratio << ","
        << features.hu_moment_1 << ","
        << features.hu_moment_2 << ","
        << features.hu_moment_3 << ","
        << features.compactness << ","
        << features.extent << std::endl;
   
   file.close();
   return 0;
 }
 
 int readDatabase(const std::string &filename, std::vector<LabeledFeature> &database) {
   database.clear();
   
   std::ifstream file(filename);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not open database file: " << filename << std::endl;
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
     LabeledFeature lf;
     
     std::getline(ss, lf.label, ',');
     
     std::getline(ss, token, ',');
     lf.features.percent_filled = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.aspect_ratio = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.hu_moment_1 = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.hu_moment_2 = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.hu_moment_3 = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.compactness = std::stod(token);
     
     std::getline(ss, token, ',');
     lf.features.extent = std::stod(token);
     
     database.push_back(lf);
   }
   
   file.close();
   return database.size();
 }
 
 int printDatabase(const std::vector<LabeledFeature> &database) {
   std::cout << "\n========== OBJECT DATABASE ==========" << std::endl;
   std::cout << "Total entries: " << database.size() << std::endl;
   std::cout << "=====================================" << std::endl;
   
   for (size_t i = 0; i < database.size(); i++) {
     std::cout << "\nEntry " << (i + 1) << ": " << database[i].label << std::endl;
     printFeatureVector(database[i].features, "");
   }
   
   std::cout << "====================================\n" << std::endl;
   return 0;
 }
 
 std::string promptForLabelGUI() {
   std::string label = "";
   cv::Mat dialog(200, 500, CV_8UC3, cv::Scalar(50, 50, 50));
   
   cv::namedWindow("Enter Object Label", cv::WINDOW_AUTOSIZE);
   
   while (true) {
     dialog.setTo(cv::Scalar(50, 50, 50));
     
     cv::putText(dialog, "TRAINING MODE", cv::Point(150, 35),
                 cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(100, 200, 255), 2);
     
     cv::putText(dialog, "Enter object label/name:", cv::Point(20, 75),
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
     
     cv::imshow("Enter Object Label", dialog);
     
     char key = cv::waitKey(0);
     
     if (key == 27) {
       cv::destroyWindow("Enter Object Label");
       return "";
     } else if (key == 13 || key == 10) {
       cv::destroyWindow("Enter Object Label");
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
 
 std::string promptForLabel() {
   std::string label;
   std::cout << "\n=== TRAINING MODE ===" << std::endl;
   std::cout << "Enter object label/name: ";
   std::getline(std::cin, label);
   return label;
 }
 
 bool databaseExists(const std::string &filename) {
   std::ifstream file(filename);
   bool exists = file.good();
   file.close();
   return exists;
 }
 
 int createDatabase(const std::string &filename) {
   std::ofstream file(filename);
   
   if (!file.is_open()) {
     std::cerr << "Error: Could not create database file: " << filename << std::endl;
     return -1;
   }
   
   file << "label,percent_filled,aspect_ratio,hu_moment_1,hu_moment_2,hu_moment_3,compactness,extent" << std::endl;
   
   file.close();
   std::cout << "Created new database: " << filename << std::endl;
   return 0;
 }