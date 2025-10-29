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
 #include <opencv2/opencv.hpp>
 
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
   int index = 0;
   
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
     
     lf.index = index++;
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
 
 int getLabelCounts(const std::vector<LabeledFeature> &database,
                    std::map<std::string, int> &label_counts) {
   label_counts.clear();
   
   for (const auto &lf : database) {
     label_counts[lf.label]++;
   }
   
   return 0;
 }
 
 int deleteLabelFromDatabase(const std::string &filename, const std::string &label) {
   std::vector<LabeledFeature> database;
   int count = readDatabase(filename, database);
   
   if (count <= 0) {
     return -1;
   }
   
   std::ofstream file(filename);
   if (!file.is_open()) {
     std::cerr << "Error: Could not open database file for writing" << std::endl;
     return -1;
   }
   
   file << "label,percent_filled,aspect_ratio,hu_moment_1,hu_moment_2,hu_moment_3,compactness,extent" << std::endl;
   
   int deleted = 0;
   for (const auto &lf : database) {
     if (lf.label == label) {
       deleted++;
       continue;
     }
     
     file << lf.label << ","
          << std::fixed << std::setprecision(6)
          << lf.features.percent_filled << ","
          << lf.features.aspect_ratio << ","
          << lf.features.hu_moment_1 << ","
          << lf.features.hu_moment_2 << ","
          << lf.features.hu_moment_3 << ","
          << lf.features.compactness << ","
          << lf.features.extent << std::endl;
   }
   
   file.close();
   return deleted;
 }
 
 int deleteSampleByIndex(const std::string &filename, int index) {
   std::vector<LabeledFeature> database;
   int count = readDatabase(filename, database);
   
   if (count <= 0 || index < 0 || index >= count) {
     return -1;
   }
   
   std::ofstream file(filename);
   if (!file.is_open()) {
     std::cerr << "Error: Could not open database file for writing" << std::endl;
     return -1;
   }
   
   file << "label,percent_filled,aspect_ratio,hu_moment_1,hu_moment_2,hu_moment_3,compactness,extent" << std::endl;
   
   for (int i = 0; i < count; i++) {
     if (i == index) continue;
     
     const auto &lf = database[i];
     file << lf.label << ","
          << std::fixed << std::setprecision(6)
          << lf.features.percent_filled << ","
          << lf.features.aspect_ratio << ","
          << lf.features.hu_moment_1 << ","
          << lf.features.hu_moment_2 << ","
          << lf.features.hu_moment_3 << ","
          << lf.features.compactness << ","
          << lf.features.extent << std::endl;
   }
   
   file.close();
   return 0;
 }
 
 int renameLabelInDatabase(const std::string &filename, 
                           const std::string &old_label,
                           const std::string &new_label) {
   std::vector<LabeledFeature> database;
   int count = readDatabase(filename, database);
   
   if (count <= 0) {
     return -1;
   }
   
   std::ofstream file(filename);
   if (!file.is_open()) {
     std::cerr << "Error: Could not open database file for writing" << std::endl;
     return -1;
   }
   
   file << "label,percent_filled,aspect_ratio,hu_moment_1,hu_moment_2,hu_moment_3,compactness,extent" << std::endl;
   
   int renamed = 0;
   for (const auto &lf : database) {
     std::string label = lf.label;
     if (label == old_label) {
       label = new_label;
       renamed++;
     }
     
     file << label << ","
          << std::fixed << std::setprecision(6)
          << lf.features.percent_filled << ","
          << lf.features.aspect_ratio << ","
          << lf.features.hu_moment_1 << ","
          << lf.features.hu_moment_2 << ","
          << lf.features.hu_moment_3 << ","
          << lf.features.compactness << ","
          << lf.features.extent << std::endl;
   }
   
   file.close();
   return renamed;
 }
 
 int clearDatabase(const std::string &filename) {
   return createDatabase(filename);
 }
 
 int openDatabaseManagementGUI(const std::string &filename) {
   std::vector<LabeledFeature> database;
   readDatabase(filename, database);
   
   std::map<std::string, int> label_counts;
   getLabelCounts(database, label_counts);
   
   int window_width = 600;
   int window_height = 500;
   int selected_index = 0;
   std::vector<std::string> labels;
   
   for (const auto &pair : label_counts) {
     labels.push_back(pair.first);
   }
   
   if (labels.empty()) {
     cv::Mat empty_dialog(200, 500, CV_8UC3, cv::Scalar(50, 50, 50));
     cv::putText(empty_dialog, "DATABASE EMPTY", cv::Point(150, 80),
                 cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);
     cv::putText(empty_dialog, "No training samples found", cv::Point(120, 120),
                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(200, 200, 200), 1);
     cv::putText(empty_dialog, "Press any key to close", cv::Point(150, 160),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);
     
     cv::namedWindow("Database Management", cv::WINDOW_AUTOSIZE);
     cv::imshow("Database Management", empty_dialog);
     cv::waitKey(0);
     cv::destroyWindow("Database Management");
     return 0;
   }
   
   cv::namedWindow("Database Management", cv::WINDOW_AUTOSIZE);
   
   bool running = true;
   while (running) {
     cv::Mat dialog(window_height, window_width, CV_8UC3, cv::Scalar(40, 40, 40));
     
     cv::rectangle(dialog, cv::Point(10, 10), cv::Point(window_width - 10, 50),
                   cv::Scalar(60, 60, 80), -1);
     cv::putText(dialog, "DATABASE MANAGEMENT", cv::Point(180, 37),
                 cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
     
     std::ostringstream total_ss;
     total_ss << "Total samples: " << database.size();
     cv::putText(dialog, total_ss.str(), cv::Point(20, 75),
                 cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);
     
     cv::rectangle(dialog, cv::Point(20, 90), cv::Point(window_width - 20, 350),
                   cv::Scalar(50, 50, 50), -1);
     cv::rectangle(dialog, cv::Point(20, 90), cv::Point(window_width - 20, 350),
                   cv::Scalar(100, 100, 100), 2);
     
     int y = 110;
     for (size_t i = 0; i < labels.size(); i++) {
       cv::Scalar bg_color = (i == selected_index) ? 
                             cv::Scalar(80, 120, 160) : cv::Scalar(50, 50, 50);
       cv::Scalar text_color = (i == selected_index) ? 
                               cv::Scalar(255, 255, 255) : cv::Scalar(200, 200, 200);
       
       cv::rectangle(dialog, cv::Point(30, y - 15), cv::Point(window_width - 30, y + 10),
                     bg_color, -1);
       
       std::ostringstream oss;
       oss << labels[i] << " (" << label_counts[labels[i]] << " samples)";
       cv::putText(dialog, oss.str(), cv::Point(40, y),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1);
       
       y += 35;
       if (y > 340) break;
     }
     
     cv::putText(dialog, "Controls:", cv::Point(20, 380),
                 cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(100, 200, 255), 1);
     
     cv::putText(dialog, "UP/DOWN - Navigate", cv::Point(40, 405),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     cv::putText(dialog, "D - Delete selected label", cv::Point(40, 425),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     cv::putText(dialog, "R - Rename selected label", cv::Point(40, 445),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     cv::putText(dialog, "C - Clear entire database", cv::Point(40, 465),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     cv::putText(dialog, "ESC - Close", cv::Point(40, 485),
                 cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
     
     cv::imshow("Database Management", dialog);
     
     int key = cv::waitKey(0);
     
     if (key == 27) {
       running = false;
     } else if (key == 82 || key == 0) {
       selected_index = (selected_index > 0) ? selected_index - 1 : labels.size() - 1;
     } else if (key == 84 || key == 1) {
       selected_index = (selected_index + 1) % labels.size();
     } else if (key == 'd' || key == 'D') {
       std::string selected_label = labels[selected_index];
       
       cv::Mat confirm(150, 450, CV_8UC3, cv::Scalar(50, 50, 50));
       cv::putText(confirm, "CONFIRM DELETE", cv::Point(130, 35),
                   cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 100, 100), 2);
       std::ostringstream confirm_text;
       confirm_text << "Delete all '" << selected_label << "' samples?";
       cv::putText(confirm, confirm_text.str(), cv::Point(30, 70),
                   cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
       cv::putText(confirm, "Y - Yes, delete    N - Cancel", cv::Point(80, 110),
                   cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
       
       cv::imshow("Database Management", confirm);
       int confirm_key = cv::waitKey(0);
       
       if (confirm_key == 'y' || confirm_key == 'Y') {
         int deleted = deleteLabelFromDatabase(filename, selected_label);
         std::cout << "Deleted " << deleted << " samples with label '" 
                   << selected_label << "'" << std::endl;
         
         readDatabase(filename, database);
         label_counts.clear();
         getLabelCounts(database, label_counts);
         labels.clear();
         for (const auto &pair : label_counts) {
           labels.push_back(pair.first);
         }
         
         if (labels.empty()) {
           running = false;
         } else {
           selected_index = std::min(selected_index, (int)labels.size() - 1);
         }
       }
     } else if (key == 'r' || key == 'R') {
       std::string old_label = labels[selected_index];
       std::string new_label = "";
       
       bool renaming = true;
       while (renaming) {
         cv::Mat rename_dialog(200, 500, CV_8UC3, cv::Scalar(50, 50, 50));
         
         cv::putText(rename_dialog, "RENAME LABEL", cv::Point(160, 35),
                     cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(100, 200, 255), 2);
         
         std::ostringstream old_text;
         old_text << "Current: " << old_label;
         cv::putText(rename_dialog, old_text.str(), cv::Point(20, 65),
                     cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);
         
         cv::putText(rename_dialog, "New label:", cv::Point(20, 95),
                     cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 255, 255), 1);
         
         cv::rectangle(rename_dialog, cv::Point(20, 105), cv::Point(480, 140),
                       cv::Scalar(70, 70, 70), -1);
         cv::rectangle(rename_dialog, cv::Point(20, 105), cv::Point(480, 140),
                       cv::Scalar(150, 150, 150), 2);
         
         cv::putText(rename_dialog, new_label, cv::Point(30, 127),
                     cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
         
         cv::putText(rename_dialog, "ENTER - Confirm    ESC - Cancel", cv::Point(100, 170),
                     cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(180, 180, 180), 1);
         
         cv::imshow("Database Management", rename_dialog);
         
         int rename_key = cv::waitKey(0);
         
         if (rename_key == 27) {
           renaming = false;
         } else if (rename_key == 13 || rename_key == 10) {
           if (!new_label.empty()) {
             int renamed = renameLabelInDatabase(filename, old_label, new_label);
             std::cout << "Renamed " << renamed << " samples from '" 
                       << old_label << "' to '" << new_label << "'" << std::endl;
             
             readDatabase(filename, database);
             label_counts.clear();
             getLabelCounts(database, label_counts);
             labels.clear();
             for (const auto &pair : label_counts) {
               labels.push_back(pair.first);
             }
           }
           renaming = false;
         } else if (rename_key == 8 || rename_key == 127) {
           if (!new_label.empty()) {
             new_label.pop_back();
           }
         } else if (rename_key >= 32 && rename_key <= 126) {
           if (new_label.length() < 20) {
             new_label += (char)rename_key;
           }
         }
       }
     } else if (key == 'c' || key == 'C') {
       cv::Mat confirm(150, 450, CV_8UC3, cv::Scalar(50, 50, 50));
       cv::putText(confirm, "CLEAR DATABASE", cv::Point(120, 35),
                   cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 100, 100), 2);
       cv::putText(confirm, "Delete ALL training samples?", cv::Point(80, 70),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
       cv::putText(confirm, "This cannot be undone!", cv::Point(110, 95),
                   cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 100, 100), 1);
       cv::putText(confirm, "Y - Yes, clear    N - Cancel", cv::Point(90, 125),
                   cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(200, 200, 200), 1);
       
       cv::imshow("Database Management", confirm);
       int confirm_key = cv::waitKey(0);
       
       if (confirm_key == 'y' || confirm_key == 'Y') {
         clearDatabase(filename);
         std::cout << "Database cleared!" << std::endl;
         running = false;
       }
     }
   }
   
   cv::destroyWindow("Database Management");
   return 0;
 }