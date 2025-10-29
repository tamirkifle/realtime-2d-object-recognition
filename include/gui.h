/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Unified GUI with embedded video feeds in grid layout.
 * Single window containing all video streams and control panel.
 */

 #ifndef GUI_H
 #define GUI_H
 
 #include <opencv2/opencv.hpp>
 #include <string>
 #include <map>
 
 struct GUIState {
   bool show_threshold;
   bool show_cleaned;
   bool show_regions;
   bool show_annotated;
   bool show_features;
   bool show_baseline;
   bool show_eigenspace;
   bool classification_mode;
   bool eigenspace_classification_mode;
   bool use_saturation;
   bool use_dynamic_threshold;
   int manual_threshold;
   int morph_close_size;
   int morph_open_size;
   float min_area_percent;
   float unknown_threshold;
   int num_training_samples;
   int num_embeddings;
   bool eigenspace_built;
   int num_regions_detected;
   std::string last_classified_label;
   double last_distance;
 };
 
 struct VideoFeed {
   std::string name;
   cv::Mat frame;
   bool enabled;
 };
 
 class UnifiedGUI {
 public:
   UnifiedGUI(int cell_width = 320, int cell_height = 240, 
              int control_panel_width = 400);
   
   void setFeed(const std::string &name, const cv::Mat &frame, bool enabled = true);
   void updateState(const GUIState &state);
   void render(cv::Mat &output);
   
   int getWidth() const { return total_width_; }
   int getHeight() const { return total_height_; }
 
 private:
   int cell_width_;
   int cell_height_;
   int right_panel_width_;
   int total_width_;
   int total_height_;
   int grid_cols_;
   int grid_rows_;
   
   std::map<std::string, VideoFeed> feeds_;
   GUIState current_state_;
   
   void drawVideoGrid(cv::Mat &canvas);
   void drawRightPanel(cv::Mat &canvas);
   void drawFeedCell(cv::Mat &canvas, const VideoFeed &feed, int row, int col);
   void drawControlsSection(cv::Mat &panel, int &y);
   void drawWorkflowSection(cv::Mat &panel, int &y);
   void drawParametersSection(cv::Mat &panel, int &y);
   void drawStatusSection(cv::Mat &panel, int &y);
   void drawParameter(cv::Mat &panel, const std::string &name, 
                      const std::string &value, int y, 
                      cv::Scalar color = cv::Scalar(255, 255, 255));
   void drawStatusIndicator(cv::Mat &panel, const std::string &label, 
                           bool active, int y);
   void drawControlItem(cv::Mat &panel, const std::string &key,
                       const std::string &description, int y);
 };
 
 /**
  * Displays error message in GUI dialog
  * @param title Error dialog title
  * @param message Error message to display
  * @param details Additional details (optional)
  */
 void showErrorDialog(const std::string &title, 
                      const std::string &message,
                      const std::string &details = "");
 
 /**
  * Displays info message in GUI dialog
  * @param title Info dialog title
  * @param message Info message to display
  */
 void showInfoDialog(const std::string &title, const std::string &message);
 
 #endif