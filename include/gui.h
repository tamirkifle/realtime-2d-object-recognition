/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Interactive GUI control panel for object recognition system.
 * Provides visual controls for training, classification, and parameter adjustment.
 */

 #ifndef GUI_H
 #define GUI_H
 
 #include <opencv2/opencv.hpp>
 #include <string>
 #include <functional>
 
 struct GUIState {
   bool show_threshold;
   bool show_cleaned;
   bool show_regions;
   bool show_annotated;
   bool show_features;
   bool show_region_info;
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
 
 struct ButtonRegion {
   cv::Rect rect;
   std::string label;
   std::function<void()> callback;
   bool is_toggle;
   bool is_active;
   cv::Scalar active_color;
   cv::Scalar inactive_color;
 };
 
 class ControlPanelGUI {
 public:
   ControlPanelGUI(int width = 500, int height = 800);
   
   void update(const GUIState &state);
   void draw(cv::Mat &panel);
   void handleMouseClick(int x, int y);
   void registerCallback(const std::string &button_name, std::function<void()> callback);
   
   cv::Mat getPanel() const { return panel_; }
 
 private:
   int width_;
   int height_;
   cv::Mat panel_;
   std::vector<ButtonRegion> buttons_;
   GUIState current_state_;
   
   void drawHeader();
   void drawWorkflowSection();
   void drawViewControlsSection();
   void drawParametersSection();
   void drawStatusSection();
   void drawButton(const ButtonRegion &button);
   void drawSectionHeader(const std::string &title, int y);
   void drawParameter(const std::string &name, const std::string &value, 
                      int y, cv::Scalar color = cv::Scalar(255, 255, 255));
   void drawStatusIndicator(const std::string &label, bool active, int y);
   
   ButtonRegion createButton(int x, int y, int w, int h, 
                            const std::string &label,
                            bool is_toggle = false);
 };
 
 void mouseCallbackWrapper(int event, int x, int y, int flags, void* userdata);
 
 #endif