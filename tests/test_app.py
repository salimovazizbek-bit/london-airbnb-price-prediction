from streamlit.testing.v1 import AppTest

PAGES = ['app_pages/1_Data_Exploration.py', 'app_pages/2_Preprocessing.py', 'app_pages/3_Model_Training.py',
         'app_pages/4_Evaluation.py', 'app_pages/5_Dashboard.py', 'app_pages/6_Price_Prediction.py']


def open_app():
    return AppTest.from_file('../app.py', default_timeout=120).run()


def test_every_page_opens():
    at = open_app()
    assert not at.exception
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception, page


def test_price_prediction():
    at = open_app()
    at.switch_page('app_pages/6_Price_Prediction.py').run()
    at.button[0].click().run()
    assert 'Predicted price' in at.success[0].value
    assert len(at.warning) == 0


def test_unusual_listing_gets_a_warning():
    at = open_app()
    at.switch_page('app_pages/6_Price_Prediction.py').run()
    at.number_input[1].set_value(6).run()
    at.button[0].click().run()
    assert 'more bedrooms than guests' in at.warning[0].value


def test_training_results_stay_after_changing_the_example():
    at = open_app()
    at.switch_page('app_pages/3_Model_Training.py').run()
    at.selectbox[0].set_value('KNN').run()
    at.button[0].click().run()
    assert len(at.metric) == 3
    at.number_input[0].set_value(5).run()
    assert len(at.metric) == 3


def test_dashboard_with_no_listings():
    at = open_app()
    at.switch_page('app_pages/5_Dashboard.py').run()
    at.sidebar.multiselect[0].set_value([]).run()
    assert 'No listings' in at.warning[0].value
